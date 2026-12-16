import argparse,json
from src.pipeline import run
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--ticker',default='AAPL'); p.add_argument('--local',action='store_true'); a=p.parse_args(); print(json.dumps(run(a.ticker,a.local),indent=2))
