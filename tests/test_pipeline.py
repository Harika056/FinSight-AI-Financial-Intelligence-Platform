import numpy as np,pandas as pd
from src.pipeline import clean,features,FEATURES,metrics,ticker_id
from src.rag import chunks
from fastapi.testclient import TestClient
from app.main import app
def sample():
    rng=np.random.default_rng(42); c=100*np.cumprod(1+rng.normal(0,.01,200)); return pd.DataFrame({'date':pd.date_range('2024-01-01',periods=200),'open':c,'close':c,'high':c+1,'low':c-1,'volume':rng.integers(100,1000,200)})
def test_clean():
    d=sample(); assert len(clean(pd.concat([d,d])))==200
def test_features(): assert np.isfinite(features(sample())[FEATURES]).all().all()
def test_target():
    d=sample(); f=features(d); expected=d.set_index('date').close.pct_change().shift(-1); np.testing.assert_allclose(f.target,expected.loc[f.date])
def test_no_future_leakage():
    d=sample(); a=features(d); d.loc[150:,'close']*=2; b=features(d); np.testing.assert_allclose(a[a.date<d.date.iloc[150]][FEATURES],b[b.date<d.date.iloc[150]][FEATURES])
def test_metrics(): assert metrics([1,2,3],[1,2,3])['mae']==0
def test_chunks(): assert len(chunks('word '*300))>1
def test_health(): assert TestClient(app).get('/health').json()=={'status':'healthy'}
def test_invalid_ticker():
    import pytest
    with pytest.raises(ValueError): ticker_id('../secret')
