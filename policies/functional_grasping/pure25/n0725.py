"""Functional approach planning from XYZ observations and calibrated robot only."""
import copy
import numpy as np
from policy import Controller

from scipy.spatial import QhullError

class Grasp(Controller):
    def plan_crop(self,points,env,q,geometry,offset,width,sign,spare):
        frame,self.length,self.cut,self.reverse=geometry
        self.direction=frame[:,0]
        self.sign=sign
        self.spare=spare
        x=points@self.direction
        mask=abs(x-x.min()-self.length*offset)<width*.0005
        if mask.sum()<48:mask=np.argsort(abs(x-x.min()-self.length*offset))[:128]
        local=points[mask]
        if self.cfg.get('rail'):
            side=local@frame[:,1]
            mid=.5*(side.min()+side.max())
            if np.ptp(side)>.035 and np.mean(abs(side-mid)<.13*np.ptp(side))<.18:
                rail=local[(side-mid)*self.cfg['rail']>0]
                if len(rail)>=60:local=rail
        self.aim=[round(self.cut,3),int(self.reverse),offset,sign]
        super().plan(local,env,q[:self.n])
        self.ref=points.mean(0,dtype=float)
        self.free=[]
        if not self.ok or not spare:return
        p,r,*_=self.arm.fk(self.cmd[self.start,:self.n])
        pads=self.hand['pad_fk'](.44*self.open+.56*self.closed)@r[0].T+p[0]
        loc=(pads@self.direction-x.min())/self.length
        # Lift fingers on the working side clear of the end while maintaining opposition.
        limit=max(.22,self.cut-.075)
        for i in np.argsort(loc[1:])[::-1][:2]:
            if loc[i+1]>limit:
                self.free.extend(self.hand['flex'][i])
    def candidates(self,points):
        for p,r,pre,score,info in super().candidates(points):
            yaw=info[2]
            side=np.array([-np.sin(yaw),np.cos(yaw),0.])
            alignment=side@self.direction
            if self.rod:
                delta=side*(self.hand['axis_centers'][True]-self.cfg['dy'])
                p=p+delta
                pre=pre+delta
                score-=100*abs(info[0]-.150)
            cost=score+9*(1-abs(alignment))+34*(self.sign!=0 and alignment*self.sign<.68)
            if self.cfg.get('steep'):
                pre=p+np.array([0.,0.,.089])
                self.elevation=90
            if self.cfg.get('roll_pinch'):
                # Keep the object stationary in the approach frame while lifting the ulnar/radial edge.
                from scipy.spatial.transform import Rotation
                spin=Rotation.from_rotvec(np.deg2rad(self.cfg['roll_pinch'])*np.array([np.cos(yaw),np.sin(yaw),0.])).as_matrix()
                center=(points.max(0)+points.min(0))*.5
                p,pre,r=center+spin@(p-center),center+spin@(pre-center),spin@r
            yield p,r,pre,cost,info
    def step(self,t,points,environment,q):
        out=super().step(t,points,environment,q)
        if self.ok and t>=self.start:
            out=out.copy()
            out[self.n:]=np.clip(self.open+self.cfg['force']*(out[self.n:]-self.open),*self.hand['limits'])
        if self.free and t>=self.start:
            out=out.copy()
            ix=np.array(self.free)+self.n
            out[ix]=self.open[self.free]*.72
        # Apply a limited tracking correction as the wrist starts to move.
        if self.ok and t>=self.end-8 and self.cfg.get("retain",0.):
            hand=q[self.n:]
            force=self.cfg["retain"]*min(1.,(t-self.end+8)/20)
            error=out[self.n:]-hand
            out[self.n:]=np.clip(out[self.n:]+force*np.clip(error,-.08,.08),*self.hand["limits"])
        return out
