import numpy as np
from motor import Stage
def edges(p,n=32):
 """Divide a stock wherever a convex hull would bridge a deep concavity."""
 x0=p[:,0].min()
 span=np.ptp(p[:,0])
 g=np.linspace(x0,x0+span,n+1)
 ang=np.arange(12)*(2*np.pi/12)
 radii=p[:,1:]@np.stack([np.cos(ang),np.sin(ang)])
 idx=np.minimum(((p[:,0]-x0)*n/span).astype(int),n-1)
 h=np.full((n,12),-np.inf)
 np.maximum.at(h,idx,radii)
 for i in np.flatnonzero(~np.isfinite(h[:,0])):h[i]=h[max(0,i-1)]
 cuts=[0,n]
 for _ in range(6):
  biggest=.0026
  split=None
  for a,b in zip(cuts,cuts[1:]):
   if b-a<5:continue
   for j in range(a+1,b-1):
    left=np.arange(a,j)[:,None,None];right=np.arange(j+1,b)[None,:,None]
    predicted=((right-j)*h[a:j,None,:]+(j-left)*h[None,j+1:b,:])/(right-left)
    missing=(predicted.max((0,1))-h[j]).clip(min=0)
    jump=float(np.sqrt(np.mean(missing**2)))
    if jump>biggest:
     biggest=jump
     split=int(np.clip(j+int(np.linalg.norm(h[j+1]-h[j])>np.linalg.norm(h[j-1]-h[j])),a+2,b-2))
  if split is None:break
  cuts=sorted(cuts+[split])
 return g[cuts]
class Monitor(Stage):
 def trial(self,ctrl,real=False):
  assert not real
  self.t=-3
  self.cost=0.
  return super().trial(ctrl,False)
 def state(self):
  x,r=super().state()
  self.t+=1
  if self.t==0:self.origin=x;self.axis=r[:,0]
  if self.t in (335,376,421,480):
   angle=np.arccos(np.clip(self.axis@r[:,0],-1.,1.))
   loss=np.linalg.norm(x[:2]-self.origin[:2])
   self.cost=max(self.cost,min(.52,.48*angle+loss*5.))
  return x,r
