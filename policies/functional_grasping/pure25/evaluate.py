"""Select by total strict wins on train. Run the held-out slice once."""
from pathlib import Path
from subprocess import check_call,Popen
import release,sys,json
from stats import calc
def values(directory,h):
 rows=[]
 for i in range(128):
  d='check4' if directory=='fourth' and i>=64 else directory
  r=json.loads((Path(d)/h/(str(i)+'.json')).read_text())
  assert r['hand']==h and r['split']=='train' and r['index']==i
  rows.append(r)
 return calc(rows),[i for i,r in enumerate(rows) if r['status']=='ok']
def select():
 choices={
  'XHand':[('four',108,'fourth'),('five',232,'fifth')],
  'Shadow':[('four',108,'fourth'),('five',232,'fifth'),('six',174,'sixth'),('seven',176,'seven'),('eight',187,'eight')],
  'Wuji':[('four',108,'fourth')]}
 args=[]
 summary={}
 for h in release.HANDS:
  base=None
  attempts=[]
  summary[h]={}
  for module,budget,d in choices[h]:
   stat,ids=values(d,h)
   if base is None:base=ids
   assert base==ids
   summary[h][module]=stat
   print(h,module,stat['win'],stat['valid'],stat['sr'],flush=True)
   attempts.append((stat['win'],-stat['mean_calls'],f'{module}_agent,{budget},{d}'))
  args.append(max(attempts)[2])
 Path('comparison.json').write_text(json.dumps(summary,indent=2))
 return args
def main():
 if '--select' in sys.argv:
  select()
  return
 if not release.LOCK.exists():
  args=select()
  check_call([sys.executable,'-B','release.py',*args])
 m=release.verify()
 check_call([sys.executable,'-B','audit.py','train'])
 a,b=map(str,release.WINDOW)
 check_call(['bash','python.sh','inputs.py','test',a,b])
 procs=[]
 for h,n in zip(release.HANDS,[26,34,17]):
  with open('final_'+h+'.log','a') as f:
   procs.append(Popen(['bash','launch.sh','final',str(n),a,b,str(m['hands'][h]['budget']),'test',h],stdout=f,stderr=f))
 assert all(p.wait()==0 for p in procs)
 check_call([sys.executable,'-B','audit.py'])
if __name__=='__main__':main()
