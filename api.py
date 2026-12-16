from fastapi import FastAPI
from engine import retrieve, analyze
app=FastAPI(title='FinSight AI')
@app.get('/health')
def health(): return {'status':'ok'}
@app.get('/research')
def research(q:str): return {'evidence':retrieve(q)}
@app.get('/analysis')
def analysis(): return analyze()
