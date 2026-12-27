import json,math,random,hashlib
from pathlib import Path
s=json.load(open('split.json'))
assert len(set(s["test"]))==len(s["test"])==6376 and len(set(s["train"]))==len(s["train"])==5685
assert not set(s["train"]) & set(s["test"])
out=[]
for split,path in [('test','test_features.jsonl'),('train','../diversity_v1/features.jsonl')]:
    data=sorted(map(json.loads,open(path)),key=lambda x:(x['height'],x['index']))
    n=len(data)
    assert n==len(s[split]) and set(x['index'] for x in data)==set(s[split])
    rng=random.Random(7183+n)
    az=[(j+rng.random())/n for j in range(n)]
    rng.shuffle(az)
    for j,row in enumerate(data):
        z=-1+0.5*(j+.5)/n
        x,y=row['center'][:2]
        b,c=row['base']
        angle=math.atan2(y-c,x-b)+(az[j]-.5)*math.pi
        h=math.sqrt(1-z*z)
        d=[h*math.cos(angle),h*math.sin(angle),z]
        assert (x-b)*d[0]+(y-c)*d[1]>0 and z<-.5
        out.append(dict(index=row['index'],split=split,rank=j,height=row['height'],direction=d,tilt=math.degrees(math.acos(-z)),azimuth_deg=180*(az[j]-.5)))
    print(split,n, data[0]['height'],data[-1]['height'],out[-n]['tilt'],out[-1]['tilt'])
random.Random(905).shuffle(out)
Path('commands.json').write_text(json.dumps(out))
print(hashlib.sha256(Path('commands.json').read_bytes()).hexdigest())
