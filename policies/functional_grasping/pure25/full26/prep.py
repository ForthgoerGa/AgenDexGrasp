import sys,os
sys.path.insert(0,os.getcwd())
from pathlib import Path
import release,inputs,trimesh,json
from concurrent.futures import ProcessPoolExecutor
release.verify()
release.roster()
assert release.sha(release.LOCK)=='05585de7ca4a65a2b1013d02dd64cb053a185eb3d5bef07ad0c1241063636df6'
# Same geometry sampling and pose seeds, one cache shared across hands.
for split,total in [('test',2000),('train',8000)]:
 inputs.rows=inputs.panel(split)
 assert len(inputs.rows)==total
 with ProcessPoolExecutor(16) as pool:
  for i,_ in enumerate(pool.map(inputs.prepare,[(split,j) for j in range(total)],chunksize=4)):
   if i%1000==999:print(split,i+1,flush=True)
 assert all(inputs.name(split,j).is_file() for j in range(total))
print('OK',flush=True)
