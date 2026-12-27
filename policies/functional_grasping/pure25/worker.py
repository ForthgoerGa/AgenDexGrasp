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
  if c is None:return dict(status='ok',win=False,reason='ik',hold=False,**info)
  result=scene.trial(c,True)
  assert result is not None
  frames,peak,air,_=result
  role=rows[i]
  win=bool(score(frames,role,a['v'].min(0),a['v'].max(0)))
  direction=bool(c.direction@(r@role['axis'])<0)
  return dict(status='ok',win=win,reason='win' if win else 'functional' if air>=121 else 'slip' if air else 'low',hold=air>=121,peak=peak,air=air,direction=direction,**info)
 finally:scene.close()
def run():
 global rows,tpl,spec,planner,split,budget
 root,h,split,lo,hi,budget,rank=sys.argv[1:8]
 lo,hi,budget,rank=map(int,[lo,hi,budget,rank])
 assert split in ('train','test')
 if split=='test':
  module=release.verify(h,lo,hi,budget)
  token=release.sha(release.LOCK)
 else:
  module=os.getenv('TRAIN_PLANNER','agent')
  token=None
 Planner=importlib.import_module(module).Planner
 rows=inputs.panel(split)
 out=Path(root)/h
 clean()
 spec,digits=rig.load(h)
 tpl=construct(spec,digits)
 planner=Planner(h,spec,tpl)
 print('PHYSX READY',h,flush=True)
 for j in range(hi-lo):
  i=lo+(j+rank)%(hi-lo)
  p=out/f'{i}.json'
  if p.exists():continue
  with p.with_suffix('.lock').open('w') as f:
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   if p.exists():continue
   start=time.monotonic()
   r=measure(i)
   clean()
   r.update(hand=h,policy=module,lock=token,budget=budget,index=i,split=split,seconds=round(time.monotonic()-start,2),backend='Isaac Sim PhysX')
   tmp=p.with_suffix('.tmp')
   tmp.write_text(json.dumps(r,allow_nan=False))
   tmp.replace(p)
   print('DONE',i,r.get('reason',r['status']),r.get('calls'),r['seconds'],flush=True)
try:run()
except BaseException:
 traceback.print_exc()
 raise
finally:app.shutdown()
