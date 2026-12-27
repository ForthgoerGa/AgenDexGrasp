"""Plan solely from a settled surface cloud, encoders and robot calibration."""
import numpy as np, copy,json,sys
from pathlib import Path
from scipy.spatial import ConvexHull,QhullError
from scipy.stats import qmc
import geom,pads,n0645,n0725,n0705
from motor import Stage
def tree(model,x):
 i=np.arange(len(model));j=np.zeros(len(i),int)
 for k in range(128):
  a=model[i,j]
  active=a[:,0]>=0
  if not active.any():return float(a[:,4].mean())
  b=a[active]
  j[active]=np.where(x[b[:,2].astype(int)]<=b[:,3],b[:,0],b[:,1]).astype(int)
 raise ValueError('tree depth')
def reconstruct(pc,m,n):
 p=pc@m
 center=(p.max(0)+p.min(0))*.5
 p-=center
 ext=np.ptp(p,0)
 groups=np.array_split(p[np.argsort(p[:,0])],n)
 low=p[:,0].min()
 grids=np.linspace(low,p[:,0].max(),n+1)
 verts=[];faces=[];parts=[];size=0
 for i in range(n):
  pts=p[(p[:,0]>=grids[i]-.0008)&(p[:,0]<=grids[i+1]+.0008)]
  if len(pts)<5:continue
  try:hull=ConvexHull(pts)
  except QhullError:continue
  if hull.volume<2e-10:continue
  v,ff=np.unique(hull.simplices.ravel(),return_inverse=True)
  verts.append(pts[v]);faces.append(size+ff.reshape(-1,3));size+=len(v);parts.append(len(hull.simplices))
 return dict(pos=m@center,rot=m,v=np.vstack(verts),f=np.vstack(faces),parts=parts,mass=.15,inertia=(ext@ext-ext**2)*.15/12,points=p.astype('f'))
def grade(result,asset,cut):
 frames,peak,air,drift=result
 pts=asset['points'];lo=pts.min(0);hi=pts.max(0)
 L=hi[0]-lo[0]
 if air<121:return (-1+min(peak,.15)*3+.002*air-min(.08,drift),0)
 loc=lo[0]+L*cut
 reserve=min(.006,L*.03)
 prev=-2;streak=best=0;ms=[]
 for t,cs,links in frames:
  forces=sum(f for d,x,f,_ in cs)
  good=sum(f for d,x,f,_ in cs if d>=0 and x<=loc-reserve)
  far=max((x for d,x,f,g in cs if f>1.e-6 or g<=0),default=10.)
  near=((links>=lo-.009).all(1)&(links<=hi+.009).all(1))
  if near.any():far=max(far,links[near,0].max())
  clear=loc+reserve-far
  ok=good>1.e-5 and good*3>=forces*2 and clear>0 and not any(d==-2 for d,*_ in cs)
  if t!=prev+1:streak=0
  prev=t;streak=streak+1 if ok else 0;best=max(best,streak)
  ms.append(np.clip(clear,-.05,.05))
 margin=float(np.quantile(ms,.20))
 return (.5*float(best>=121)+.003*best+min(peak,.2)+5*margin-2*drift,best)
class Planner:
 def __init__(self,h,spec,tpl):
  self.h=h;self.tpl=tpl
  self.axes=np.load('axis.npz')['tree'];self.bound=np.load('bound.npz')['tree']
  self.mod={'XHand':n0645,'Shadow':n0705,'Wuji':n0725}[h]
  src=Path('../../../cross_a077_tri')
  self.cfg=json.loads((src/'tri.json').read_text())
  self.cfg.pop('preview',None)
  self.robot={k:spec[k] for k in ('base','offsets','axes','limits','home','tool','cal')}
  self.robot['cal']['pads']=pads.calibrate(spec['nodes'],spec['hl'],json.loads((src/'code/a055.json').read_text()))
 def geometry(self,pc):
  m=geom.frame(pc);a=geom.vector(pc,m);b=geom.vector(pc,m*[-1,1,-1])
  v=.5*(tree(self.axes,a)+1-tree(self.axes,b))
  if v<.5:m=m*[-1,1,-1];a=b
  frac=tree(self.bound,a)
  return m,float(np.ptp(pc@m[:,0])),frac,float(abs(v-.5)*2)
 def configs(self,L,cut):
  off=float(np.clip(cut*.42,.115,.25));width=int(np.clip(L*cut*850,42,86))
  yield off,width,-2,0,0,0,0,False
  for dz,dy,dx,a,spare,shift in [(-5,0,0,0,True,0),(-2,0,0,0,False,0),(-6,0,0,0,False,-.045),(-3,8,5,6,True,0),(1,-6,-5,-6,False,-.035),(-9,0,7,9,True,.035),(-4,-12,0,0,False,0),(-6,10,-8,-9,True,-.012),(0,0,11,12,False,.032),(-9,0,-4,0,False,-.055),(-4,0,0,0,True,-.07)]:
   for sign in (1,-1):yield max(.09,off+shift),width,dz,dy,dx,a,sign,spare
  for u in qmc.Halton(7,scramble=False).random(250)[1:]:
   yield float(np.clip(off+.17*(u[0]-.5),.08,.35)),int(np.clip(width*(.6+.65*u[1]),32,100)),-14+18*u[2],-18+36*u[3],-14+32*u[4],-22+46*u[5],1 if u[6]>.5 else -1,u[1]<.36
 def make(self,pc,env,q,g,i,params):
  off,width,dz,dy,dx,angle,sign,spare=params
  cfg=copy.deepcopy(self.cfg)
  cfg.update(dx=cfg['dx']+.001*dx,dy=cfg['dy']+.001*dy,dz=cfg['dz']+.001*dz,pitch=cfg['pitch']+angle,force=1.075 if i%4 in (1,2) else 1.025)
  if i>=23:
   cfg.update(steep=bool(i%2),force=[1.,1.06,1.13][i%3],curl=cfg['curl']+(-.12,.08,.16,0)[i%4])
   cfg['robust'].update(thumb_lead=[-5,0,6][i%3])
  if i>=52:
   cfg['steep']=bool(i%3)
   cfg['roll_pinch']=[-11.,11.,-5.,5.,0.][i%5]
   cfg['force']=[1.,1.08,1.14][i%3]
   cfg['retain']=[.1,.45][(i//3)%2]
   cfg['override']=dict(thumb_lead=[-6.,4.,10.,0.][(i//2)%4],thumb_tip=[.16,-.12,0.][i%3],sync=True)
   if i%5==2 and self.h!='XHand':cfg['rail']=(-1 if i%2 else 1)
  c=self.mod.Grasp(self.robot,cfg)
  c.plan_crop(pc,env,q,g,off,width,sign,spare)
  return c
 def choose(self,pc,env,q,budget):
  m,L,frac,conf=self.geometry(pc)
  cut=float(np.clip(frac-.02,.18,.68))
  g=m,L,cut,False
  variants=[]
  thin=np.ptp(pc[:,2])<.021
  strict=max(.19,frac-min(.045,.0045/L))

  side=np.cross(m[:,0],np.array([0.,0.,1.]))
  side/=max(1e-6,np.linalg.norm(side))
  for bins,shift,axial in [(13,0.,0.),(7,1.25,-.7),(18,-1.25,.7),(5,0.,-1.)]:
   asset=reconstruct(pc,m,bins)
   asset['pos']+=.001*(shift*side+axial*m[:,0])
   if bins==5:
    v=asset['v']
    spread=np.ptp(v,axis=0)
    v[:,1:]*=1.-np.minimum(.045,.0009/spread[1:])
    asset['pos'][2]=-np.min(v@asset['rot'][2])+.00015
   variants.append((Stage(self.tpl,asset),asset))
  top=-100;selected=None;calls=0;success=0;log=[];robust=0
  seen=set()
  try:
   for i,param in enumerate(self.configs(L,cut)):
    if i>=budget:break
    c=self.make(pc,env,q,g,i,param)
    if not c.ok:continue
    key=tuple(c.cmd[[145,200,247,355]].round(4).ravel())+(c.cfg['force'],tuple(c.free))
    if key in seen:continue
    seen.add(key)
    grades=[];holds=[]
    for j,(proxy,asset) in enumerate(variants):
     if j==3 and (min(holds)<121 or not (thin or self.h=='Shadow')):break
     result=proxy.trial(copy.deepcopy(c))
     calls+=1
     val,best=grade(result,asset,strict)
     if result[2]>=121 and best<121:
      full,passed=grade(result,asset,frac)
      if passed>=121:best=passed;val=.55*full+.45*val
     grades.append(val);holds.append(best)
     if j==0 and best<121:break
     if j==1 and best<121 and top>1.8:break
    hits=sum(x>=121 for x in holds)
    peak=grades[0]
    val=float(.30*peak+.32*np.mean(grades[:3])+.38*min(grades[:3])+.66*min(3,hits))
    if len(grades)==4:val+=.12 if holds[3]>=121 else -.34
    log.append([i,round(val,3),holds])
    if val>top:top=val;selected=c;pick=i
    success+=hits>=1
    robust+=hits>=3
    if hits>=3 and (top>3.39 or (robust>=2 and top>3.1) or robust>=4):break
    if success>=12 and top>=2.2:break
  finally:
   for proxy,_ in variants:proxy.close()
  return selected,dict(calls=calls,hits=success,robust=robust,chosen=pick if selected else None,rating=round(float(top),3),fraction=round(frac,4),confidence=round(conf,3),log=log)
