import os,requests,pandas as pd,streamlit as st,plotly.express as px
from dotenv import load_dotenv
load_dotenv(); base=os.getenv('API_URL','http://localhost:8000')
st.set_page_config(page_title='FinSight AI',layout='wide'); st.title('FinSight AI'); st.caption('Financial research • educational use only')
ticker=st.sidebar.text_input('Ticker','AAPL'); page=st.sidebar.radio('Workspace',['Market overview','Statistics','Model evaluation','Drift monitoring','Financial sentiment','Document research'])
def call(path,payload=None):
    r=requests.get(base+path,timeout=120) if payload is None else requests.post(base+path,json=payload,timeout=180); r.raise_for_status(); return r.json()
try:
    if page=='Market overview':
        d=pd.DataFrame(call('/prices/'+ticker)); st.plotly_chart(px.line(d,x='date',y='close')); st.plotly_chart(px.histogram(d,x='return'))
    elif page in ['Statistics','Model evaluation','Drift monitoring']:
        r=call('/report/'+ticker)
        if page=='Statistics': st.json(r['statistics'])
        elif page=='Model evaluation': st.json(r['model'])
        else: st.dataframe(pd.DataFrame(r['drift']))
    elif page=='Financial sentiment':
        text=st.text_area('Financial text');
        if st.button('Analyze') and text.strip(): st.json(call('/sentiment',{'text':text}))
    else:
        q=st.text_area('Question about indexed reports')
        if st.button('Research') and q.strip():
            r=call('/research',{'question':q}); st.write(r['answer'])
            for i,s in enumerate(r['sources'],1):
                with st.expander(f'[{i}] {s["source"]} page {s["page"]}'): st.write(s['text'])
except Exception as e: st.error(str(e))
