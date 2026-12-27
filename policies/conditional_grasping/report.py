"""Validate complete, paired rollout records before writing a report."""
from collections import Counter,defaultdict
from pathlib import Path
import json, math, csv, hashlib,sys
splits=json.load(open('split.json'))
cells=['XHand','Shadow','Wuji']
names={'test':'测试集','train':'训练集'}
sizes={'train':5685,'test':6376}
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
assert sha('split.json')=='4b05042c990f85cf5754d63f9dcd964d7aa63e1c7d7958efc3a4c51bde194df0'
assert sha('commands.json')=='188df8d42b3197ed812720ddd38d3642273cc84bc2ad654ad100da4831a45029'
assert sha('src/cloud_grasp/thin_hold.json')=='6de4820bb4702d8d4c52d691fa93eb2f0ce16e1f76d99f599cc6ab80f18193b2'
cmds=json.load(open('commands.json'))
cmd={r['index']:r for r in cmds}
assert len(cmd)==len(cmds)==sum(sizes.values())
assets={int(i):r for i,r in json.load(open('assets.json')).items()}
assert set(assets)==set(cmd)
geo={}
for s,ids in splits.items():
    assert len(ids)==len(set(ids))==sizes[s]
    features=sorted(map(json.loads,open(f'{s}_features.jsonl')),key=lambda r:(r['height'],r['index']))
    assert set(r['index'] for r in features)==set(ids) and len(features)==len(ids)
    for j,f in enumerate(features):
        i=f['index']
        r=cmd[i]
        geo[i]=f
        x,y,z=r['direction']
        assert r['rank']==j and r['split']==s and r['height']==f['height']
        assert -1<=z<-.5 and math.isclose(math.hypot(x,y,z),1.0)
        assert z==-1+.5*(j+.5)/len(ids)
        assert 0<=r['tilt']<60 and math.isclose(r['tilt'],math.degrees(math.acos(-z)))
        assert sum((a-b)*d for a,b,d in zip(f['center'],f['base'],[x,y]))>0
for k in ['asset_id','base_model_id','parent_id','group_id']:
    a,b=[{assets[i][k] for i in ids} for ids in splits.values()]
    assert not a&b
expected={(i,h) for i in cmd for h in cells}
records={}
live='--live' in sys.argv
for line in open('results.jsonl'):
    if live and not line.endswith('\n'):continue
    r=json.loads(line)
    h,rig=r['cell'].split('.',1)
    i=r['index']
    assert rig=='xArm7.Table.Vertical' and (i,h) in expected and (i,h) not in records
    c=cmd[i]
    assert r['split']==c['split'] and r['side']==0 and r['direction']==c['direction']
    if r['skip']:
        assert r['skip'] in ('below_pad','table_clearance','too_wide') and 'result' not in r
        r['status']=r['skip']
    else:
        v=r['result']
        assert v['grip_aligned']==(v['grip_deg']<15)
        assert 0<=v['aligned_ticks']<=v['lift_ticks']<=481
        assert v['success']==(v['grip_aligned'] and v['aligned_ticks']>=121)
        r['status']=('success' if v['success'] else 'lift_zero' if v['lift_ticks']==0 else 'lift_short' if v['lift_ticks']<121 else 'angle')
    records[i,h]=r
print('unique',len(records),'missing',len(expected-records.keys()),'skips',Counter(r['skip'] for r in records.values()))
if live:
    print('complete objects',sum(all((i,h) in records for h in cells) for i in cmd))
    sys.exit()
assert expected==records.keys()
assert Path('errors.jsonl').read_text().strip()==''
assert Path('full.log').read_text().strip().endswith('done')
bounds=[0,30,45,55,60]
def band(i):
    return next(f'{a}–<{b}°' for a,b in zip(bounds,bounds[1:]) if a<=cmd[i]['tilt']<b)
def stats(ids,hand):
    group=[records[i,h] for i in ids for h in (cells if hand=='all' else [hand])]
    counts=Counter(r['status'] for r in group)
    n=sum(not r['skip'] for r in group)
    win=counts['success']
    return dict(objects=len(ids),attempts=len(group),skip=len(group)-n,valid=n,wins=win,
                rate=win/n if n else None,counts=dict(counts))
def display(d):
    return f"{d['wins']:,}/{d['valid']:,} ({d['rate']:.2%})" if d['valid'] else '—'
result={}
text=['# 三手条件抓取全量评测 · 倾角 <60°','',
      'A077 shared 的 5,685 个训练开发物体和 6,376 个测试物体。三只手均使用 xArm7 桌面垂直安装，冻结 V17 条件策略，每个物体每手一次。','',
      '| 手型 | 训练成功数 / 有效数 | 测试成功数 / 有效数 | 训练跳过 | 测试跳过 |','|---|---:|---:|---:|---:|']
for h in cells+['all']:
    a,b=[stats(splits[s],h) for s in ['train','test']]
    text.append('| '+' | '.join(['三手合计' if h=='all' else h,display(a),display(b),str(a['skip']),str(b['skip'])])+' |')
text+=['','## 评测口径','',
       '沿用 A077 的静置高度筛选和原始摆放。每个集合内按物体静置高度排序，倾角从竖直向下量起，在 0° 至 60° 内按余弦等间隔分配，低物体配小角度。方位在机械臂近侧半平面分层抽取。三手共用指令。倾角和高度相关，不能从角度分组单独推断角度的因果影响。',
       '','第 265 帧掌面法向误差必须严格小于 15°。从该帧开始评估，需连续 121 个采样点同时满足掌面误差 <15°、有效手部接触和相对静置位置抬升 ≥100 mm，采样率 120 Hz。仅在执行前按原几何预筛跳过，规划失败计失败。三手合计按有效次数加权。','',
       '测试集含 6,376 个不同资产，来自 1,287 个模型组，包含同模型不同缩放版本。训练与测试的资产、基础模型、父物体和模型组均无交集。每个资产等权。结果为 MuJoCo 仿真成功率。']
for s in ['test','train']:
    ids=splits[s]
    result[s]={}
    text+=['','## '+names[s],'','| 分组 | 物体数 | XHand | Shadow | Wuji |','|---|---:|---:|---:|---:|']
    for label,fn in [('全部',lambda i:'全部'),('倾角',band),('来源',lambda i:assets[i]['source_dataset']),('形状',lambda i:geo[i]['shape'])]:
        g=defaultdict(list)
        for i in ids:g[fn(i)].append(i)
        result[s][label]={}
        for group,subset in sorted(g.items()):
            st={h:stats(subset,h) for h in cells+['all']}
            result[s][label][group]=st
            text.append('| '+' | '.join([group,str(len(subset))]+[display(st[h]) for h in cells])+' |')
    text+=['','| 手型 | 未达到有效抬升 | 抬升保持不足 | 抬升保持达标但角度失败 |','|---|---:|---:|---:|']
    for h in cells:
        c=result[s]['全部']['全部'][h]['counts']
        text.append('| '+' | '.join([h]+[str(c.get(k,0)) for k in ['lift_zero','lift_short','angle']])+' |')
text+=['','[逐次结果](trials.csv) · [汇总数据](summary.json) · [方向清单](commands.json) · [策略参数](src/cloud_grasp/thin_hold.json)','',
       '复核时在本目录执行 `python3 report.py`。原始记录保存在 `results.jsonl`，物体清单为 `split.json`。']
with open('trials.csv','w',encoding='utf-8-sig',newline='') as output:
    writer=csv.writer(output)
    metrics=['success','feasible','grip_deg','grip_aligned','lift_ticks','aligned_ticks']
    writer.writerow(['split','index','asset_id','group_id','source','scale','hand','tilt_deg','azimuth_deg','dx','dy','dz','height_mm','width_lower_mm','opening_mm','table_bound_mm','skip','status']+metrics)
    for i,h in sorted(records):
        c,r,a=cmd[i],records[i,h],assets[i]
        writer.writerow([c['split'],i,a['asset_id'],a['group_id'],a['source_dataset'],a['scaling_mode'],h,c['tilt'],c['azimuth_deg'],*c['direction'],r['height_mm'],r['width_lower_mm'],r['opening_mm'],r['table_bound_mm'],r['skip'],r['status']]+[r.get('result',{}).get(k) for k in metrics])
Path('summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
Path('REPORT.md').write_text('\n'.join(text)+'\n')
print('\n'.join(text[:10]))
