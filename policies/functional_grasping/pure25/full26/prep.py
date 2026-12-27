import sys,os
sys.path.insert(0,os.getcwd())
from pathlib import Path
import release,inputs,trimesh,json
from concurrent.futures import ProcessPoolExecutor
release.verify()
release.roster()
assert release.sha(release.LOCK)=='4ef78ee1fb049070c14099341c36f3a0a43bc4f2df3c6eace72ab91fc494addc'
# Same geometry sampling and pose seeds, one cache shared across hands.
for split,total in [('test',2000),('train',8000)]:
 inputs.rows=inputs.panel(split)
 assert len(inputs.rows)==total
 with ProcessPoolExecutor(16) as pool:
  for i,_ in enumerate(pool.map(inputs.prepare,[(split,j) for j in range(total)],chunksize=4)):
   if i%1000==999:print(split,i+1,flush=True)
 assert all(inputs.name(split,j).is_file() for j in range(total))
print('OK',flush=True)
