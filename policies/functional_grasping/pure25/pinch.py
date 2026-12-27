"""Oppose the thumb to the middle finger at a measured handle cross-section."""
import numpy as np
from policy import smooth
from scipy.spatial.transform import Rotation
def precision(c,pc,g,u):
 axis,L,cut,_=g
 a=axis[:,0]
 x=pc@a
 loc=x.min()+L*np.clip(cut*(.36+.42*u[0]),.115,.47)
 near=pc[abs(x-loc)<.022]
 if len(near)<20:return
 side=a.copy();side[2]=0.;side/=max(.0001,np.linalg.norm(side))
 _,old,*_=c.arm.fk(c.cmd[c.grip,:c.n])
 if side@old[0,:,1]<0:side=-side
 up=np.array([0.,0.,1.])
 front=np.cross(side,up)
 pitch=np.deg2rad(4.+24.*u[1])
 rot=np.stack([-np.sin(pitch)*front-np.cos(pitch)*up,side,np.cos(pitch)*front-np.sin(pitch)*up],1)
 rot=Rotation.from_rotvec((u[2]-.5)*.22*front).as_matrix()@rot
 opened,b,_,_=c.hand['poses'][True]
 closed=c.hand['shape'](b,1.01+.18*u[4],1.18+.28*u[5])
 ix=c.hand['thumb']
 closed[ix[-1]]=np.clip(closed[ix[-1]]+.4*(u[6]-.5),*c.hand['limits'][:,ix[-1]])
 locs=near@front
 h=near[:,2].max()-c.floor
 width=np.ptp(locs)
 ctr=.5*(locs.min()+locs.max())*front+np.median(near@side)*side
 ctr[2]=c.floor+max(.006,.39*h)
 # Find the closure at which opposing pad centres first straddle the stock.
 def at(t):return c.hand['pad_fk'](opened+t*(closed-opened))@rot.T
 lo,hi=.22,.97
 for _ in range(7):
  t=.5*(lo+hi);p=at(t)
  if (p[2]-p[0])@front>width+.012:lo=t
  else:hi=t
 p=at(lo)
 target=ctr-.5*(p[0]+p[2])+front*.018*(u[3]-.5)+up*.013*(u[7]-.75)
 n=c.n
 pts=target+np.array([.173,.083,0.,.162])[:,None]*up
 idx=[105,145,189,c.high]
 r=np.repeat(rot[None],4,axis=0)
 dst=c.arm.ik(c.cmd[idx,:n],pts,r,22)
 if c.arm.check(dst,pts,r)[0].max()>.002 or abs(dst-c.cmd[idx,:n]).max()>.95:return
 from policy import interpolate
 c.power=False
 c.original=dst[[2,3]].copy()
 c.open=opened.copy()
 c.closed=closed.copy()
 c.cmd[1:,:n]=np.vstack([interpolate(a,b,k) for a,b,k in zip([c.cmd[0,:n],*dst[:3],dst[2],dst[3]],[*dst[:3],dst[2],dst[3],dst[3]],[105,40,44,76,90,125])])
 tick=np.arange(481)
 advance=min(.48,lo*.63)
 f=advance*smooth((tick-70)/100)+(1.-advance)*smooth((tick-191)/56)
 c.cmd[:,n:]=opened*smooth(tick/105)[:,None]+f[:,None]*(closed-opened)
 c.cmd[:,ix+n]=c.cmd[np.clip(tick+int(15*(u[2]-.5)),0,480)[:,None],ix+n]
 c.cfg['force']=1.+.16*u[5]
 c.cfg['retain']=.25
 c.mix=None
