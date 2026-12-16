import re, hashlib, json
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, ks_2samp
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from app.config import RAW, PROCESSED, MODELS, REPORTS
FEATURES = ['return','log_return','ma5','ma20','ma50','volatility','momentum','volume_change','lag1','lag2','lag3','rsi']
def ticker_id(ticker):
    ticker = ticker.upper().strip()
    if not re.fullmatch(r'[A-Z0-9^=-]{1,15}', ticker): raise ValueError('Invalid ticker')
    return ticker

def download(ticker, start='2020-01-01'):
    import yfinance as yf
    ticker = ticker_id(ticker)
    df = yf.download(ticker,start=start,auto_adjust=True,progress=False)
    if df.empty: raise ValueError('No market data returned')
    if isinstance(df.columns,pd.MultiIndex): df.columns=df.columns.get_level_values(0)
    df=df.reset_index(); df.columns=[str(c).lower().replace(' ','_') for c in df.columns]
    df.to_csv(RAW/f'{ticker}.csv',index=False)
    return df

def clean(df):
    df=df.copy(); cols=['open','high','low','close','volume']
    df['date']=pd.to_datetime(df.date,errors='coerce')
    for c in cols: df[c]=pd.to_numeric(df[c],errors='coerce')
    df=df.replace([np.inf,-np.inf],np.nan).dropna(subset=['date']+cols)
    return df[(df.close>0)&(df.open>0)&(df.low>0)&(df.high>=df.low)&(df.volume>=0)].drop_duplicates('date').sort_values('date').reset_index(drop=True)

def features(df):
    d=clean(df); c=d.close; r=c.pct_change(); d['return']=r; d['log_return']=np.log(c/c.shift())
    for w in (5,20,50): d[f'ma{w}']=c/c.rolling(w).mean()-1
    d['volatility']=r.rolling(20).std(); d['momentum']=c.pct_change(10); d['volume_change']=d.volume.pct_change()
    for i in (1,2,3): d[f'lag{i}']=r.shift(i)
    delta=c.diff(); gain=delta.clip(lower=0).rolling(14).mean(); loss=(-delta.clip(upper=0)).rolling(14).mean()
    d['rsi']=100*gain/(gain+loss); d.loc[(gain+loss)==0,'rsi']=50
    d['target']=r.shift(-1)
    return d.replace([np.inf,-np.inf],np.nan).dropna(subset=FEATURES+['target']).reset_index(drop=True)

def stats(d):
    split=int(len(d)*.7); threshold=d.iloc[:split].volatility.median(); test=d.iloc[split:]; a=test.loc[test.volatility>threshold,'target']; b=test.loc[test.volatility<=threshold,'target']
    if min(len(a),len(b))<2: raise ValueError('Insufficient volatility groups')
    t,p=ttest_ind(a,b,equal_var=False)
    return dict(mean_return=float(d['return'].mean()),annualized_volatility=float(d['return'].std()*np.sqrt(252)),high_mean=float(a.mean()),low_mean=float(b.mean()),p_value=float(p),high_n=len(a),low_n=len(b),limitation='Exploratory Welch test; serial dependence may invalidate nominal p-values.')

def metrics(y,p): return dict(mae=float(mean_absolute_error(y,p)),rmse=float(np.sqrt(mean_squared_error(y,p))),r2=float(r2_score(y,p)))

def train(d,ticker):
    import mlflow, mlflow.sklearn, joblib, os
    if len(d)<150: raise ValueError('Need at least 150 feature rows')
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI','sqlite:///mlflow.db')); mlflow.set_experiment(f'FinSight-{ticker}')
    x=d[FEATURES]; y=d.target; a=int(len(d)*.7); b=int(len(d)*.85)
    xt,yt=x.iloc[:a-1],y.iloc[:a-1]; xv,yv=x.iloc[a:b-1],y.iloc[a:b-1]; xs,ys=x.iloc[b:],y.iloc[b:]
    from sklearn.dummy import DummyRegressor
    candidates={'ZeroBaseline':DummyRegressor(strategy='constant',constant=0),'Ridge':make_pipeline(StandardScaler(),Ridge()),'RandomForest':RandomForestRegressor(n_estimators=100,max_depth=5,min_samples_leaf=10,random_state=42,n_jobs=-1)}
    scores={}; digest=hashlib.sha256(d.to_csv(index=False).encode()).hexdigest()
    for name,m in candidates.items():
        with mlflow.start_run(run_name=name):
            cv=-cross_val_score(m,xt,yt,cv=TimeSeriesSplit(n_splits=5,gap=1),scoring='neg_mean_absolute_error'); m.fit(xt,yt)
            tr=metrics(yt,m.predict(xt)); va=metrics(yv,m.predict(xv)); scores[name]={'train':tr,'validation':va,'cv_mae':float(cv.mean()),'cv_std':float(cv.std()),'overfit_gap':va['mae']-tr['mae']}
            mlflow.log_params({'dataset_sha256':digest,'model':name,'seed':42}); mlflow.log_metrics({'cv_mae':float(cv.mean()),'validation_mae':va['mae'],'train_mae':tr['mae']})
    best=min(scores,key=lambda n:scores[n]['validation']['mae']); m=candidates[best]; pred=m.predict(xs); result={'selected_model':best,'candidates':scores,'test':metrics(ys,pred),'baseline':metrics(ys,np.zeros(len(ys))),'dataset_sha256':digest}
    with mlflow.start_run(run_name='FinalEvaluation'):
        mlflow.log_param('selected_model',best); mlflow.log_metrics(result['test']); mlflow.sklearn.log_model(m,artifact_path='model',registered_model_name=f'FinSight-{ticker}')
    joblib.dump(m,MODELS/f'{ticker}.joblib'); pd.DataFrame({'date':d.iloc[b:].date,'actual':ys,'predicted':pred}).to_csv(REPORTS/f'{ticker}_predictions.csv',index=False)
    return result

def drift(d):
    a=int(len(d)*.7); result=[]
    for f in FEATURES:
        s,p=ks_2samp(d.iloc[:a][f],d.iloc[a:][f]); result.append({'feature':f,'ks':float(s),'p':float(p),'flag':bool(p<.05/len(FEATURES))})
    return result

def run(ticker,local=False):
    ticker=ticker_id(ticker); d=features(pd.read_csv(RAW/f'{ticker}.csv') if local else download(ticker)); d.to_csv(PROCESSED/f'{ticker}.csv',index=False)
    result={'statistics':stats(d),'model':train(d,ticker),'drift':drift(d),'rows':len(d)}; (REPORTS/f'{ticker}.json').write_text(json.dumps(result,indent=2)); return result
