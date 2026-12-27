import json,os,sys
from pathlib import Path
from multiprocessing import get_context
import numpy as np
from scipy.spatial.transform import Rotation
from simulation.rigs import build
from simulation.rollout import settle
from evaluate_height import load
from cloud_grasp.clouds import world_object
from cloud_grasp.policy import support_plane
from cloud_grasp.direction import CELLS

def measure(r):
    spec=build(CELLS[0])
    obj=load(Path(os.environ["BANK"]),r["index"])
    _,_,target,_,s=settle(spec,obj)
    pc=world_object(obj["cloud"], s.xmat[target], s.xpos[target]).astype(float)
    env=spec["cloud"]
    center=pc.mean(0)
    local=(np.abs(env[:,:2]-center[:2])<.18).all(1)
    floor=support_plane(env[local,2],pc[:,2])
    angle=np.linspace(0,np.pi/2,48,endpoint=False)
    span=np.ptp(pc[:,:2]@np.stack((np.cos(angle),np.sin(angle))),axis=0)
    perp=np.ptp(pc[:,:2]@np.stack((-np.sin(angle),np.cos(angle))),axis=0)
    j=np.argmin(span*perp)
    width,length=sorted([1000*span[j],1000*perp[j]])
    height=1000*(pc[:,2].max()-floor)
    a,b,c=sorted((width,length,height))
    form="rod" if c/b>=2 else "flat" if b/a>=2 else "compact" if c/a<1.5 else "other"
    return dict(r,height=round(height,3),width=round(width,3),length=round(length,3),shape=form,mass=round(float(obj['mass'])*1000,2),parts=sum(k.startswith("h") for k in obj),center=center.tolist(),base=spec["base"][:2,3].tolist())
if __name__=="__main__":
    folder=Path(__file__).resolve().parent
    rows=json.loads((folder/'train_meta.json').read_text())
    build(CELLS[0])
    with get_context('fork').Pool(48) as pool,(folder/'features.jsonl').open('x') as f:
        for i,row in enumerate(pool.imap_unordered(measure,rows)):
            print(json.dumps(row),file=f,flush=True)
            if i%500==0:print(i,flush=True)
    print("done")
