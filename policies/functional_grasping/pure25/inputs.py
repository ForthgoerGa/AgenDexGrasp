from pathlib import Path
import json,hashlib,numpy as np
from scipy.spatial.transform import Rotation as R
def panel(split):
 p=Path('..')/split
 m=json.loads((p/'manifest.json').read_text())
 assert hashlib.sha256((p/'panel.jsonl').read_bytes()).hexdigest()==m['hashes']['panel.jsonl']
 return list(map(json.loads,(p/'panel.jsonl').open()))
def name(split,i):return Path('assets')/f'{split}{i}.npz'
def prepare(k):
 import geom,rawpool
 split,i=k
 fn=name(split,i)
 if fn.exists():return
 obj=rows[i]
 rng=np.random.default_rng(obj['seed'])
 v,f,parts=rawpool.decompose(obj)
 v=v.astype(float)
 a=rng.uniform(-np.pi,np.pi)
 pos=np.array([rng.uniform(.39,.48),rng.uniform(-.10,.10),-v[:,2].min()+.003])
 m=obj['mass_kg'];ext=np.ptp(v,axis=0)
 rot=R.from_euler('z',a).as_matrix()
 c=geom.cloud(v,f,obj['seed'])
 tmp=fn.with_suffix('.tmp')
 with tmp.open('wb') as out:np.savez(out,v=v,f=f,parts=parts,pos=pos,mass=m,inertia=(ext@ext-ext**2)*m/12,rot=rot,points=c)
 tmp.replace(fn)
if __name__=='__main__':
 import sys,trimesh
 from concurrent.futures import ProcessPoolExecutor
 split=sys.argv[1];lo,hi=map(int,sys.argv[2:4])
 assert split in ('train','test')
 if split=='test':
  import release
  release.verify(lo=lo,hi=hi)
 rows=panel(split)
 Path('assets').mkdir(exist_ok=True)
 with ProcessPoolExecutor(16) as pool:list(pool.map(prepare,[(split,i) for i in range(lo,hi)]))
 print('prepared',split,lo,hi,flush=True)
