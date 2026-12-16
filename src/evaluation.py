import json,re,time,argparse
from src.rag import answer
from app.config import REPORTS
def evaluate(cases):
    rows=[]
    for c in cases:
        start=time.perf_counter(); r=answer(c['question']); ids=[int(x) for x in re.findall(r'\[(\d+)\]',r['answer'])]; hit=any(s['source']==c['expected_source'] and (not c.get('expected_page') or s['page']==c['expected_page']) for s in r['sources']); rows.append({**c,**r,'retrieval_hit':hit,'valid_citations':bool(ids) and all(1<=i<=len(r['sources']) for i in ids),'latency':time.perf_counter()-start,'human_groundedness':None,'human_correctness':None})
    if not rows: raise ValueError('No evaluation cases')
    result={'retrieval_hit_rate':sum(r['retrieval_hit'] for r in rows)/len(rows),'citation_validity_rate':sum(r['valid_citations'] for r in rows)/len(rows),'results':rows}; (REPORTS/'rag_evaluation.json').write_text(json.dumps(result,indent=2)); return result
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('cases'); a=p.parse_args(); print(evaluate(json.load(open(a.cases,encoding='utf-8'))))
