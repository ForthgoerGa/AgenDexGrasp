from pathlib import Path
import numpy as np,json,pickle
def load(h):
 i={'XHand':0,'Shadow':8,'Wuji':16}[h]
 s=pickle.loads(Path(f'../../../cross_a077_tri/fit/rig{i}.pkl').read_bytes())
 paths=[]
 for p,_,k,_,_ in s['nodes']:
  paths.append((paths[p] if p>=0 else ()) + (() if k is None else (k,)))
 fingers=[paths[t][0] for t in s['tips']]
 digits=[(fingers.index(p[0]) if p else -1,False) for p in paths]
 return s,digits
