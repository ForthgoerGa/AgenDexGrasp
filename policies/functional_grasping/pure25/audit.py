"""Summarize complete sealed test episodes without emitting object-level test data."""
from pathlib import Path
import json,sys,math
from stats import calc
import release
def read(split,hand,config):
 lo,hi=cfg[split+'_range']
 records={}
 for i in range(lo,hi):
  root='final' if split=='test' else config['training_folder']
  if root=='fourth' and split=='train' and i>=64:root='check4'
  fn=Path(root)/hand/(str(i)+'.json')
  r=json.loads(fn.read_text())
  assert r['hand']==hand and r['split']==split and r['index']==i and r['backend']=='Isaac Sim PhysX'
  assert r['status'] in ('reset','ok')
  if split=='test':
   assert r['lock']==lock and r['policy']==config['policy'] and r['budget']==config['budget']
  if r['status']=='ok':
   assert type(r['win']) is bool and type(r['hold']) is bool
   if r['win']:assert r['hold'] and r['air']>=121 and r['peak']>=.1
   assert not r['log'] or max(x[0] for x in r['log'])<config['budget']
  records[i]=r
 if split=='test':
  assert len(list((Path('final')/hand).glob('*.json')))==hi-lo
 return records
def summary(rows):
 s=calc(rows)
 w,n=s['win'],s['valid']
 p=w/n;z=1.959964
 c=p+z*z/(2*n)
 d=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
 s.update(wilson95=[round(100*x/(1+z*z/n),2) for x in (c-d,c+d)],reset=len(rows)-n,all_rate=round(100*w/len(rows),2),meets_85=100*w>=85*n)
 return s
def report(split):
 a={h:read(split,h,cfg['hands'][h]) for h in release.HANDS}
 common=set.intersection(*({i for i,r in rows.items() if r['status']=='ok'} for rows in a.values()))
 return {h:dict(individual=summary(list(rows.values())),common=summary([rows[i] for i in sorted(common)])) for h,rows in a.items()}
if __name__=='__main__':
 cfg=release.verify();lock=release.sha(release.LOCK)
 assert cfg['roster']==release.roster()
 out=dict(sha256=lock,roster=cfg['roster'],train=report('train'))
 if 'train' not in sys.argv:out['test']=report('test')
 for split in ('train','test'):
  if split not in out:continue
  for h,r in out[split].items():
   p,c=r['individual'],r['common']
   print(split,h,p['win'],p['valid'],p['sr'],p['wilson95'],'common',c['win'],c['valid'],c['sr'],'reset',p['reset'],'hold',p['hold'],'per roster',p['all_rate'])
 Path('results.json' if 'test' in out else 'train_results.json').write_text(json.dumps(out,indent=2)+'\n')
