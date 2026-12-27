import numpy as np
from grip20_shape import shape
def frame(pc):
 center=pc.mean(0,dtype=float)
 mat=np.linalg.eigh(np.cov(pc.T))[1][:,::-1]
 mat[:,2]=np.cross(mat[:,0],mat[:,1])
 return mat
def vector(pc,mat):
 p=pc@mat
 L=np.ptp(p[:,0])
 u=(p[:,0]-p[:,0].min())/L
 order=np.argsort(u)
 a=p[order,1:]
 b=np.searchsorted(u[order],np.linspace(0,1.00001,25))
 b=np.clip(b,0,len(u))
 rows=[]
 for i in range(24):
  pts=a[b[i]:b[i+1]]
  if len(pts)<8:pts=a[max(0,b[i]-16):b[i+1]+16]
  if len(pts)<3:pts=a[-30:]
  width=np.maximum(np.ptp(pts,0),1.e-6)
  mid=(pts.max(0)+pts.min(0))*.5
  z=np.abs((pts-mid)/width)
  rows.append([*width,*np.sort(width)/L,np.linalg.norm(mid-a.mean(0)),*z.mean(0),*(z<.15).mean(0),*z.std(0),len(pts)/len(u)])
 r=np.asarray(rows)
 ext=np.ptp(p,0)
 g,_=shape(pc,mat,L)
 vec=np.r_[ext,ext[1:]/L,ext[2]/ext[1],r.ravel(),r[:12].mean(0)-r[12:].mean(0),r[:9].std(0),r[-9:].std(0),g]
 return np.nan_to_num(vec.astype('f'))
def cloud(v,f,seed):
 import trimesh as tm
 return tm.sample.sample_surface(tm.Trimesh(v,f,process=False),8192,seed=seed+805)[0].astype('f')
def features(r):
 import rawpool
 v,f,_=rawpool.decompose(r)
 pc=cloud(v,f,r['seed'])
 m=frame(pc)
 z=[]
 for k in (1,-1):
  n=m*[k,1,k]
  z.append((vector(pc,n),int(n[:,0]@r['axis']<0),r['fraction'],['head','stock','body','jaw'].index(r['source'])))
 return z
if __name__=='__main__':
 import json,rawpool,trimesh
 from concurrent.futures import ProcessPoolExecutor
 rows=list(map(json.loads,open('../train/panel.jsonl')))
 with ProcessPoolExecutor(24) as pool:
  data=[]
  for i,f in enumerate(pool.map(features,rows,chunksize=10)):
   data.extend(f)
   if not i%500:print(i,flush=True)
 x,y,b,c=map(np.asarray,zip(*data))
 np.savez('trainfeatures.npz',x=x,y=y,b=b,c=c)
 print(x.shape)
