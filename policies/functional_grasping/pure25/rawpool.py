"""Training-only geometry proposals. Proposed masks are explicitly unverified, kept out of the manual metric."""
import numpy as np,hashlib,json,os,re,math
from pathlib import Path
from functools import lru_cache
base=Path('curriculum')
def decompose(r):
    blob=Path(r['mesh']).read_bytes()
    if hashlib.sha256(blob).hexdigest()!=r['sha']:raise ValueError('changed_mesh')
    parts=re.split(rb'\no [^\n]*\n',blob)[1:]
    if not 1<=len(parts)<=150:raise ValueError('parts')
    vv=[];ff=[];counts=[]
    for p in parts:
        pts,fs=p.split(b'\nf ',1)
        vv.append(pts[2:].replace(b'\nv ',b' '))
        ff.append(fs.strip().replace(b'\nf ',b' '))
        counts.append(fs.count(b'\nf ')+1)
    v=np.fromstring(b' '.join(vv).decode(),sep=' ').reshape(-1,3)*r['scale']
    f=np.fromstring(b' '.join(ff).decode(),sep=' ',dtype='i').reshape(-1,3)-1
    if f.min()!=0 or f.max()!=len(v)-1 or len(f)!=sum(counts):raise ValueError('invalid_faces')
    tri=v[f];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);w=np.linalg.norm(cross,axis=1)
    w/=w.sum()
    pt=np.average(tri.mean(1),axis=0,weights=w)
    outer=np.einsum('fi,fj,f->ij',tri.sum(1),tri.sum(1),w)
    cov=(outer+np.einsum('fki,fkj,f->ij',tri,tri,w))/12-np.outer(pt,pt)
    _,frame=np.linalg.eigh(cov)
    frame=frame[:,::-1]
    frame[:,2]*=np.sign(np.linalg.det(frame))
    v=(v-pt)@frame
    v-=(v.max(0)+v.min(0))/2
    return v.astype('f'),f,counts
