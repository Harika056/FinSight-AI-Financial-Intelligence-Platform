import json
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from app.config import REPORTS,PROCESSED
from src.pipeline import ticker_id
from src.rag import answer
from src.sentiment import analyze
app=FastAPI(title='FinSight AI')
class Question(BaseModel): question:str=Field(min_length=1,max_length=2000)
class Text(BaseModel): text:str=Field(min_length=1,max_length=10000)
@app.get('/health')
def health(): return {'status':'healthy'}
@app.get('/report/{ticker}')
def report(ticker:str):
    try: p=REPORTS/f'{ticker_id(ticker)}.json'
    except ValueError as e: raise HTTPException(400,str(e))
    if not p.exists(): raise HTTPException(404,'Run the research pipeline first')
    return json.loads(p.read_text())
@app.get('/prices/{ticker}')
def prices(ticker:str):
    import pandas as pd
    try: p=PROCESSED/f'{ticker_id(ticker)}.csv'
    except ValueError as e: raise HTTPException(400,str(e))
    if not p.exists(): raise HTTPException(404,'Dataset missing')
    return pd.read_csv(p)[['date','close','return']].to_dict('records')
@app.post('/research')
def research(q:Question):
    try: return answer(q.question)
    except (ValueError,FileNotFoundError) as e: raise HTTPException(400,str(e))
@app.post('/sentiment')
def sentiment(t:Text): return analyze(t.text)
