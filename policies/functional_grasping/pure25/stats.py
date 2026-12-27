import json,sys,statistics as st
from pathlib import Path
from collections import Counter
def calc(a):
 v=[r for r in a if r['status']=='ok']
 n=len(v)
 def count(k):return sum(bool(r.get(k)) for r in v)
 if not n:return {}
 w=count('win')
 return dict(done=len(a),valid=n,win=w,sr=round(100*w/n,2),hold=count('hold'),pred=count('hits'),wrong_forecast=sum(bool(r.get('hits')) and not r['win'] for r in v),direction=count('direction'),reasons=dict(Counter(r['reason'] for r in v)),mean_calls=round(st.mean(r['calls'] for r in v),1),mean_sec=round(st.mean(r['seconds'] for r in v),1))
def report(d):
 a={}
 for h in ('XHand','Shadow','Wuji'):
  folder=Path(d)/h
  a[h]=[json.loads(p.read_text()) for p in folder.glob('*.json')]
 common=set.intersection(*({r['index'] for r in rows if r['status']=='ok'} for rows in a.values()))
 return {h:(calc(rows),calc([r for r in rows if r['index'] in common])) for h,rows in a.items()}
if __name__=='__main__':
 for d in sys.argv[1:]:
  print(d)
  for h,(a,b) in report(d).items():print(h,a,'common',b.get('win'),b.get('valid'))
