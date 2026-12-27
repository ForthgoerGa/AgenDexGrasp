"""Evaluate the fixed A077 objects with the retained conditional policy."""
import os,json,hashlib,time,sys,traceback,math,random
from pathlib import Path
from multiprocessing import get_context
from cloud_grasp.direction import CELLS
from cloud_grasp.robust_search import configure
from evaluate_height import build,load,run
import screen_height
from cloud_grasp.near import require_near
root=Path('..')
banks={k: Path(os.environ['SHARED'])/v/'bank' for k,v in [('test','main'),('train','fit')]}
profile=json.load(open('cloud_grasp/thin_hold.json'))

def trial(job):
    row,cell=job
    i=row['index']
    bank=banks[row['split']]
    d=row['direction']
    try:
        assert math.isclose(math.hypot(*d),1) and d[2]<-0.5
        rec,=screen_height.measure((bank,cell,i,[d]))
        rec['split']=row['split']
        if not rec['skip']:
            cfg=configure(cell,d,profile)
            cfg['near_only']=True
            rec['result'],=run(build(cell),load(bank,i),[cfg],direction=d)
        return rec
    except Exception:
        return dict(index=i,cell=cell,split=row['split'],error=traceback.format_exc())

if __name__=='__main__':
    workers=int(sys.argv[1])
    path=root/'commands.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='188df8d42b3197ed812720ddd38d3642273cc84bc2ad654ad100da4831a45029'
    jobs=[(r,c) for r in json.load(path.open()) for c in CELLS]
    assert len(jobs)==36183
    random.Random(1912).shuffle(jobs)
    start=time.monotonic()
    for c in CELLS:build(c)
    p=root/'results.jsonl'
    known=set()
    for file in root.glob('results*.jsonl'):
        for r in map(json.loads,file.open()):
            key=r['index'],r['cell']
            assert key not in known
            known.add(key)
    jobs=[job for job in jobs if (job[0]['index'],job[1]) not in known]
    print('start',time.ctime(),len(jobs),workers)
    with p.open('a') as output,(root/'errors.jsonl').open('a') as errors,get_context("fork").Pool(workers) as pool:
        for n,r in enumerate(pool.imap_unordered(trial,jobs),1):
            print(json.dumps(r),file=errors if 'error' in r else output,flush=True)
            if 'error' in r: print(r)
            if n%200==0 or n==len(jobs):print(n,len(jobs),round(time.monotonic()-start,2),time.ctime())
    print('done')
