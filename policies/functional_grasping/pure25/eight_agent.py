"""Plan solely from a settled surface cloud, encoders and robot calibration."""
import numpy as np, copy,json,sys
from pathlib import Path
from scipy.spatial import ConvexHull,QhullError
from scipy.stats import qmc
from segment import Monitor,edges
import pinch
import geom,pads,n0645,n0725,n0705
from motor import Stage
from policy import smooth
def refine(seed,u,side):
 c=copy.deepcopy(seed)
 t=164
 scale=.55 if u[6]<.4 else 1.
 delta=scale*((u[0]-.5)*.012*c.direction+(u[1]-.5)*.010*side+np.array([0,0,(u[2]-.55)*.006]))
 src=c.cmd[[c.grip,c.high],:c.n]
 x,r,*_=c.arm.fk(src)
 dst=c.arm.ik(src,x+delta,r,10)
 if abs(dst-src).max()>.2 or c.arm.check(dst,x+delta,r)[0].max()>.001:return None
 diff=dst-src
 ticks=np.arange(t,len(c.cmd))
 lift=smooth((ticks-c.grip)/(c.high-c.grip))[:,None]
 c.cmd[t:,:c.n]+=smooth((ticks-t)/28.)[:,None]*(diff[0]+lift*(diff[1]-diff[0]))
 c.original=dst.copy()
 c.cfg['force']=float(np.clip(c.cfg['force']*(.92+.21*u[3]),.94,1.26))
 ix=c.hand['thumb']
 lead=int(round((u[4]-.5)*18))
 for seq in [c.cmd[:,c.n:],getattr(c,'mix',None)]:
  if seq is None:continue
  times=np.arange(t,c.end+12)
  seq[np.ix_(times,ix)]+=smooth((times-t)/10.)[:,None]*(seq[np.ix_(times+lead,ix)]-seq[np.ix_(times,ix)])
  d=(c.closed-c.open)*((u[5]-.44)*.19)
  d[ix]=0
  seq[t:]=np.clip(seq[t:]+smooth((ticks-t)/42.)[:,None]*d,*c.hand['limits'])
 return c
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
 low=p[:,0].min()
 grids=edges(p) if n==0 else np.linspace(low,p[:,0].max(),n+1)
 n=len(grids)-1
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
  for u in qmc.Halton(7,scramble=False).random(360)[1:]:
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
  models=[(13,0.,0.),(7,1.25,-.7),(18,-1.25,.7),(5,0.,-1.)]
  more=self.h=='Shadow'
  if more:models=[(4,0.,0.),(13,0.,0.),(7,1.25,-.7),(18,-1.25,.7),(0,0.,0.),(3,.35,.45)]
  for bins,shift,axial in models:
   asset=reconstruct(pc,m,bins)
   asset['pos']+=.001*(shift*side+axial*m[:,0])
   if bins==5:
    v=asset['v']
    spread=np.ptp(v,axis=0)
    v[:,1:]*=1.-np.minimum(.045,.0009/spread[1:])
    asset['pos'][2]=-np.min(v@asset['rot'][2])+.00015
   if bins==0 and shift:
    asset['mass']*=1.2;asset['inertia']*=1.2
   variants.append((Monitor(self.tpl,asset),asset))
  top=-100;selected=None;calls=0;success=0;log=[];robust=0
  seen=set()
  elite=[]
  moves=qmc.Halton(8,scramble=False).random(380)[1:]
  try:
   for i,param in enumerate(self.configs(L,cut)):
    if i>=budget:break
    c=None
    special=more and i>=23 and i%4==1
    precise=more and i>=24 and i%4==0
    if special:
     u=moves[i]
     param=(float(np.clip(cut*.59,.145,.42)),62,-6.,0.,-2.,-12.,1 if (i//4)%2 else -1,False)
    if i>=72 and elite and more and i%4==2:
     u=moves[i]
     c=refine(elite[int(u[7]**2*len(elite))][1],u,side)
    elif i>=108 and elite and not special:
     u=moves[i-108]
     if i%4!=0 and (top>-.8 or i%2):
      seed=elite[int(u[7]**2*len(elite))][1]
      c=refine(seed,u,side)
     elif i%4==0:
      param=(float(np.clip(cut*(.4+.34*u[0]),.115,.42)),*param[1:])
    if c is None:c=self.make(pc,env,q,g,i,param)
    if not c.ok:continue
    if special:
     u=moves[i]
     bias=(13,11,13,10,22)[(i//4)%5]
     scale=np.array([.44,.46,.5,.44,.41,.41,.36,.45])
     v=np.clip(moves[bias-1]+scale*(u-.5),0.,1.)
     pinch.precision(c,pc,g,v)
    elif precise:pinch.precision(c,pc,g,moves[i//4])
    elif more and i>=23 and i%4==3:
     c.cfg['force']=1.165
     c.cfg['retain']=.53
    key=tuple(c.cmd[[145,200,247,355]].round(4).ravel())+(c.cfg['force'],tuple(c.free))
    if key in seen:continue
    seen.add(key)
    grades=[];holds=[];risk=[]
    for j,(proxy,asset) in enumerate(variants):
     if j==3 and (min(holds)<121 or not (thin or self.h=='Shadow')):break
     if j>=4 and min(holds[:3])<121:break
     result=proxy.trial(copy.deepcopy(c))
     calls+=1
     val,best=grade(result,asset,strict)
     if result[2]>=121 and best<121:
      full,passed=grade(result,asset,frac)
      if passed>=121:best=passed;val=.55*full+.45*val
     risk.append(proxy.cost)
     grades.append(val);holds.append(best)
     if j==0 and best<121:break
     if j==1 and best<121 and top>1.8:break
    hits=sum(x>=121 for x in holds)
    peak=grades[0]
    val=float(.30*peak+.32*np.mean(grades[:3])+.38*min(grades[:3])+.66*min(3,hits))
    if len(grades)>=4:val+=.12 if holds[3]>=121 else -.16
    if hits>=2:val+=.14-.75*np.mean(risk)-.44*max(risk)
    if len(grades)==6:val+=sum(.10 if n>=121 else -.18 for n in holds[4:])
    elite.append((val,c))
    elite.sort(key=lambda x:-x[0])
    del elite[6:]
    log.append([i,round(val,3),holds])
    if val>top:top=val;selected=c;pick=i
    success+=hits>=1
    robust+=hits>=3
    if more:
     if hits==6 and (top>3.63 or (top>3.37 and robust>=2) or robust>=4):break
     if robust>=3 and top>3.25 or robust>=6:break
    elif hits>=3 and (top>3.39 or (robust>=2 and top>3.1) or robust>=4):break
    if success>=17 and top>=2.75:break
  finally:
   for proxy,_ in variants:proxy.close()
  return selected,dict(calls=calls,hits=success,robust=robust,chosen=pick if selected else None,rating=round(float(top),3),fraction=round(frac,4),confidence=round(conf,3),log=log)
