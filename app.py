import streamlit as st
import pandas as pd
from engine import retrieve, analyze, ROOT
st.set_page_config(page_title='FinSight AI',layout='wide')
st.title('FinSight AI — Financial Intelligence')
st.warning('Demo uses synthetic data; not investment advice.')
q=st.text_input('Research question','What are the revenue risks?')
for hit in retrieve(q):
    st.markdown('**'+hit['source']+'**'); st.write(hit['text']); st.caption(f"Retrieval score: {hit['score']:.3f}")
df=pd.read_csv(ROOT/'data'/'prices.csv'); st.line_chart(df.set_index('date').close)
st.subheader('Chronological holdout evaluation'); st.json(analyze())
