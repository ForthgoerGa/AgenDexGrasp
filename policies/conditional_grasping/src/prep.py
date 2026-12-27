import json, os, hashlib
from pathlib import Path
from multiprocessing import get_context
from features_full import measure,build,CELLS
base=Path(os.environ['SHARED'])
s=json.load(open('../split.json'))
assert s['test']==json.load(open(base/'complete.json'))['ids']
assert set(s['train'])==set(json.load(open(base/'dev.json')))
assert not set(s['train'])&set(s['test'])
for k,digest in [('test','547e76d77205d1f7e4f4f0c8d562c1010a84ea4f6f8ac892da308d3491af12d3'),('train','43ebc83773d195b4ca94776008b78fd70e12c68e2ddd837f8d235dd7a480b788')]:
    print(k,hashlib.sha256(json.dumps(s[k]).encode()).hexdigest(),len(s[k]))
    assert hashlib.sha256(json.dumps(s[k] if k=='test' else json.load(open(base/'dev.json'))).encode()).hexdigest()==digest
build(CELLS[0])
with get_context('fork').Pool(48) as pool,open('../test_features.jsonl','x') as out:
    for n,r in enumerate(pool.imap_unordered(measure,[dict(index=i) for i in s['test']]),1):
        print(json.dumps(r),file=out,flush=True)
        if n%500==0: print(n)
print('done')
