from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LinearRegression
from scipy.stats import ttest_1samp
ROOT=Path(__file__).parent

def retrieve(question, k=3):
    docs=list((ROOT/'data').glob('*.txt'))
    passages=[(p.name,s.strip()) for p in docs for s in p.read_text(encoding='utf-8').split('\n\n') if s.strip()]
    if not passages: return []
    v=TfidfVectorizer(stop_words='english'); x=v.fit_transform([s for _,s in passages]); scores=cosine_similarity(v.transform([question]),x)[0]
    return [{'source':passages[i][0],'text':passages[i][1],'score':float(scores[i])} for i in scores.argsort()[::-1][:k] if scores[i]>0]

def analyze():
    df=pd.read_csv(ROOT/'data'/'prices.csv').sort_values('date'); y=df.close.to_numpy(); split=int(len(y)*.8); x=np.arange(len(y)).reshape(-1,1); model=LinearRegression().fit(x[:split],y[:split]); pred=model.predict(x[split:]); baseline=np.repeat(y[split-1],len(pred)); returns=pd.Series(y).pct_change().dropna(); return {'mae':float(np.mean(abs(pred-y[split:]))),'baseline_mae':float(np.mean(abs(baseline-y[split:]))),'next_estimate':float(model.predict([[len(y)]])[0]),'mean_return':float(returns.mean()),'p_value':float(ttest_1samp(returns,0).pvalue)}
