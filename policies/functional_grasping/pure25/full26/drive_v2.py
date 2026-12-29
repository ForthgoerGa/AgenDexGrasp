"""Run from pure25. Allocate more workers to hands with more estimated work left."""
import sys,os,json,time,random,subprocess,tempfile,fcntl
from pathlib import Path
sys.path.insert(0,os.getcwd())
import release
D=Path('full26')
def log(*args):print(time.strftime('%F %T'),*args,flush=True)
def working_set():
 cgroup=Path('/sys/fs/cgroup/memory')
 stats={k:int(v) for k,v in (line.split() for line in (cgroup/'memory.stat').read_text().splitlines())}
 used=int((cgroup/'memory.usage_in_bytes').read_text())
 # Keep active, dirty and writeback pages in the estimate.
 evictable=max(0,stats['inactive_file']-stats['dirty']-stats['writeback'])
 return (used-evictable)/1024**3
current=working_set
def run():
 os.umask(0o077)
 monitor=(D/'run.lock').open('a')
 fcntl.flock(monitor,fcntl.LOCK_EX|fcntl.LOCK_NB)
 m=release.verify()
 assert release.sha(release.LOCK)=='05585de7ca4a65a2b1013d02dd64cb053a185eb3d5bef07ad0c1241063636df6'
 release.roster()
 counts={'train':8000,'test':2000}
 protocol=dict(parent=release.sha(release.LOCK),hands=m['hands'],counts=counts,
  files={p:release.sha(D/p) for p in ['multi.py','prep.py','drive.py']},
  seed=426033,metric='wins / all reset-valid episodes whose predicted working direction agrees in sign with reference, irrespective of outcome',control='one official attempt per hand per object; all previews in Isaac Sim')
 lock=D/'protocol.json'
 if lock.exists():assert json.loads(lock.read_text())==protocol
 else:
  with lock.open('x') as f:json.dump(protocol,f,indent=2)
 log('LOCK',release.sha(lock))
 assert all(release.sha(D/name)==v for name,v in json.loads((D/'scheduler.json').read_text())['files'].items())
 for i in range(100):
  t=(D/'prep.log').read_text()
  if t.strip().endswith('OK'):break
  assert 'Traceback' not in t,t[-500:]
  time.sleep(5)
 else:raise TimeoutError('prep')
 assert all(len(list(Path('assets').glob(s+'*.npz')))==n for s,n in counts.items())
 order=[]
 rng=random.Random(protocol['seed'])
 a=list(range(8000));b=list(range(2000))
 rng.shuffle(a);rng.shuffle(b)
 for i in range(2000):order.extend([('test',b[i])]+[('train',x) for x in a[4*i:4*i+4]])
 weights={'Shadow':53,'XHand':37,'Wuji':21}
 for wave in range(4):
  with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='fg26-') as q:
   queue=Path(q)
   sizes={}
   for h in weights:
    seen=set()
    for s in counts:
     d=D/s/h;d.mkdir(parents=True,exist_ok=True)
     seen.update((s,int(p.stem)) for p in d.glob('*.json'))
    jobs=[x for x in order if x not in seen]
    sizes[h]=len(jobs)
    (queue/h).write_text('0')
    (queue/(h+'.json')).write_text(json.dumps(jobs))
   log('remaining',sizes,'working GiB',round(current(),1))
   if not sum(sizes.values()):break
   work=D/'workers'/str(time.time_ns())
   work.mkdir(parents=True)
   active={};seq=0;failures=0;prev=0;last=0
   while True:
    for p,(h,home) in list(active.items()):
     if p.poll() is None:continue
     del active[p]
     text=(home/'log').read_text(errors='replace')
     if 'Traceback' in text or '\nEND\n' not in text:
      log('worker exited',h,home,p.returncode,text[-260:])
      failures+=1
    n={h:sum(1 for x in active.values() if x[0]==h) for h in weights}
    try:todo={h:sizes[h]-int((queue/h).read_text()) for h in weights}
    except ValueError:continue
    if time.monotonic()-last>90:
     last=time.monotonic()
     log('pending',todo,'workers',n,'working GiB',round(current(),1),'errors',failures)
    if not active and (sum(todo.values())==0 or failures>30):break
    cap=int((D/'slots').read_text()) if (D/'slots').exists() else 86
    if sum(todo.values()) and len(active)<cap and failures<=30 and current()<427:
     h=max(weights,key=lambda h:weights[h]*todo[h]/(n[h]+1))
     home=(work/f'{seq}_{h}').resolve()
     seq+=1;home.mkdir()
     with (home/'log').open('w') as fd:
      p=subprocess.Popen(['nice','-n','8','bash','kit.sh','full26/multi_v2.py',h,q],stdout=fd,stderr=fd,env=dict(os.environ,HOME=str(home)))
     active[p]=(h,home)
     time.sleep(.65)
    else:time.sleep(2)
   if failures>30:raise RuntimeError('worker failure limit')
 assert all(len(list((D/s/h).glob('*.json')))==size for s,size in counts.items() for h in weights)
 release.verify()
 log('FINISHED')
 subprocess.run([sys.executable,'-B','full26/report.py','--final'],check=True)
if __name__=='__main__':run()
