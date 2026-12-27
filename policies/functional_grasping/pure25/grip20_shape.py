"""Compute taper, continuity, cross-section and feasible grip lengths from XYZ."""
import numpy as np
def shape(pc,frame,length):
    p=pc@frame
    x=(p[:,0]-p[:,0].min())/length
    yz=p[:,1:]
    feats=[]
    sections=[]
    for r in (.042,.065):
        widths=[]
        for u in np.linspace(.06,.94,13):
            a=yz[np.abs(x-u)<r]
            if len(a)<10:a=yz[np.argsort(np.abs(x-u))[:24]]
            b=a@np.linalg.eigh(np.cov(a.T))[1]
            ab=np.maximum(np.ptp(b,axis=0),.0001)
            widths.append([*ab,np.linalg.norm(ab)])
        widths=np.array(widths)
        sections.append(widths)
        for side in [widths,widths[::-1]]:
            for j in (0,2):
                z=side[:,j]
                e=z[:4]
                f=z[-4:]
                feats.extend([np.median(e),np.median(e)/length,np.median(e)/np.median(f),np.std(e)/e.mean(),np.std(z[:6])/z[:6].mean(),z[0]/e.mean(),np.mean(np.abs(np.diff(z[:5])))/e.mean()])
    ends=[]
    for v in [x,1-x]:
        summary=[]
        for u,w in [(0,.025),(.055,.036),(.14,.049),(.24,.054),(.34,.054),(.46,.05)]:
            sel=np.abs(v-u)<w
            if sel.sum()<15:sel=np.argsort(np.abs(v-u))[:32]
            a=yz[sel]
            b=a@np.linalg.eigh(np.cov(a.T))[1]
            dims=np.maximum(np.ptp(b,axis=0),.0001)
            z=(b-(b.max(0)+b.min(0))/2)/dims
            # Surface occupancy separates flared loops, broad bowls and solid handles.
            bins=np.clip(((z+.5)*8).astype(int),0,7)
            grid=np.bincount(bins[:,0]*8+bins[:,1],minlength=64).reshape(8,8)
            core=np.linalg.norm(z,axis=1)
            summary.append([*dims,*np.abs(a.mean(0)-yz.mean(0))/length,dims[0]/dims[1],len(a)/length,
                     np.mean(grid>0),np.mean(grid[2:6,2:6]>0),np.mean(core<.25),np.mean(core>.54),
                     np.mean(abs(z[:,1])<.12),np.mean(abs(z[:,0])<.12),*z.std(0),*abs(z.mean(0))])
        mat=np.array(summary)
        end=np.r_[mat.ravel(),mat.std(0),np.abs(np.diff(mat,axis=0)).mean(0),
                  (mat[0,:2]/mat[1:4,:2].mean(0)),(mat[-1,:2]/mat[:3,:2].mean(0))]
        ends.append(end)
    return np.r_[feats,*ends,ends[0]-ends[1]],np.array(sections)
def transition(sec,positive,stock):
    # Detect a stable grip followed by an abrupt change, comparing two slice widths.
    candidates=[]
    for profile in sec:
        w=profile[::-1] if positive else profile
        z=w[:,0] if stock else w[:,2]
        sign=np.sign(np.median(z[-4:])-np.median(z[:4]))
        def fit(j):
            a,b=z[:j],z[j:]
            change=sign*(np.median(b)-np.median(a))
            return change-.85*a.std()-.35*b.std()+.15*abs(a[-1]-b[0])
        scores=[fit(j) for j in range(4,10)]
        candidates.append(.06+(3.5+np.argmax(scores))*.88/12)
    return min(min(candidates),.53 if stock else .70),abs(candidates[0]-candidates[1])
