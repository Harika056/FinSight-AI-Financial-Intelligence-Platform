from functools import lru_cache
@lru_cache(maxsize=1)
def model():
    from transformers import pipeline
    return pipeline('text-classification',model='ProsusAI/finbert',device=-1)
def analyze(text):
    if not text.strip(): raise ValueError('Empty text')
    return model()(text,truncation=True,max_length=512)[0]
