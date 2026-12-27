import os,sys
sys.path.insert(0,os.getcwd())
from motor import *
import importlib,release
from judge import score
import fcntl,json,hashlib,inputs,rig
def measure(i):
 a=dict(np.load(inputs.name(split,i)))
 scene=Stage(tpl,a)
 try:
  with scene:
   x,r,v=scene.settle(960)
   if x[2]<-.01 or v>.2 or abs(x[1])>.32 or not .25<x[0]<.7:return dict(status='reset')
   pc=scene.cloud(x,r);q=scene.angles()
  c,info=planner.choose(pc,spec['cloud'],q,budget)
  if c is None:
   axis=planner.geometry(pc)[0][:,0]
   return dict(status='ok',win=False,reason='ik',hold=False,direction=bool(axis@(r@rows[i]['axis'])<0),**info)
  result=scene.trial(c,True)
  assert result is not None
  frames,peak,air,_=result
  role=rows[i]
  win=bool(score(frames,role,a['v'].min(0),a['v'].max(0)))
  direction=bool(c.direction@(r@role['axis'])<0)
  return dict(status='ok',win=win,reason='win' if win else 'functional' if air>=121 else 'slip' if air else 'low',hold=air>=121,peak=peak,air=air,direction=direction,**info)
 finally:scene.close()
def working_set():
 cgroup=Path('/sys/fs/cgroup/memory')
 stats={k:int(v) for k,v in (line.split() for line in (cgroup/'memory.stat').read_text().splitlines())}
 used=int((cgroup/'memory.usage_in_bytes').read_text())
 # Keep active, dirty and writeback pages in the estimate.
 evictable=max(0,stats['inactive_file']-stats['dirty']-stats['writeback'])
 return (used-evictable)/1024**3
def run():
 global rows,tpl,spec,planner,split,budget
 h,qdir=sys.argv[1:3]
 qdir=Path(qdir)
 dst=Path("full26")
 lock=json.loads((dst/'protocol.json').read_text())
 assert release.sha(release.LOCK)==lock['parent']
 assert all(release.sha(dst/p)==x for p,x in lock['files'].items())
 spec0=release.verify()['hands'][h]
 module=spec0['policy'];budget=spec0['budget']
 assert lock['hands'][h]==spec0
 token=release.sha(dst/'protocol.json')
 panels={s:inputs.panel(s) for s in lock['counts']}
 clean()
 spec,digits=rig.load(h)
 tpl=construct(spec,digits)
 planner=importlib.import_module(module).Planner(h,spec,tpl)
 print('READY',h,flush=True)
 jobs=json.loads((qdir/(h+'.json')).read_text())
 for t in range(110):
  with (qdir/h).open('r+') as f:
   fcntl.flock(f,fcntl.LOCK_EX)
   j=int(f.read())
   if j>=len(jobs):break
   f.seek(0);f.truncate();f.write(str(j+1));f.flush()
  split,i=jobs[j]
  rows=panels[split]
  assert 0<=i<len(rows)==lock['counts'][split]
  p=dst/split/h/f'{i}.json'
  if p.exists():continue
  start=time.monotonic()
  print('BEGIN',split,i,flush=True)
  r=measure(i)
  clean()
  r.update(hand=h,policy=module,lock=token,budget=budget,index=i,split=split,seconds=round(time.monotonic()-start,2),backend='Isaac Sim PhysX')
  tmp=p.with_suffix('.tmp')
  tmp.write_text(json.dumps(r,allow_nan=False))
  tmp.replace(p)
  print('DONE',split,i,r.get('reason',r['status']),r['seconds'],flush=True)
  if working_set()>470:break
 print('END',flush=True)
try:run()
except BaseException:
 traceback.print_exc()
 raise
finally:app.shutdown()
