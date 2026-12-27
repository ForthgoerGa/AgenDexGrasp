"""Aggregate runs without publishing per-object test results."""
import json,os,sys,math,csv,hashlib
from collections import Counter
from datetime import datetime
from pathlib import Path
sys.path.insert(0,os.getcwd())
import release
from concurrent.futures import ThreadPoolExecutor
pool=ThreadPoolExecutor(max_workers=16)
D=Path('full26')
H=release.HANDS
final='--final' in sys.argv
m=release.verify()
p=json.loads((D/'protocol.json').read_text())
token=release.sha(D/'protocol.json')
assert p['parent']==release.sha(release.LOCK) and p['hands']==m['hands']
assert all(release.sha(D/k)==v for k,v in p['files'].items())
if final:release.roster()
def pct(w,n):
 return round(100*w/n,3) if n else None
def metric(rows):
 w=sum(r['win'] for r in rows)
 n=len(rows)
 z=1.959964
 if n:
  q=w/n
  u=q+z*z/(2*n)
  d=z*math.sqrt(q*(1-q)/n+z*z/(4*n*n))
  ci=[round(100*i/(1+z*z/n),2) for i in [u-d,u+d]]
 else:ci=None
 return dict(n=n,wins=w,sr=pct(w,n),wilson95=ci,reasons=dict(Counter(r['reason'] for r in rows)),hold=sum(r['hold'] for r in rows))
def splitreport(s,n):
 samples={};dig=hashlib.sha256()
 for h in H:
  samples[h]={}
  paths=sorted((D/s/h).glob('*.json'))
  for f,data in zip(paths,pool.map(Path.read_bytes,paths)):
   r=json.loads(data)
   i=int(f.stem)
   assert 0<=i<n and r['index']==i and i not in samples[h]
   assert (r['split'],r['hand'],r['lock'],r['backend'])==(s,h,token,'Isaac Sim PhysX')
   assert r['policy']==p['hands'][h]['policy'] and r['budget']==p['hands'][h]['budget']
   assert r['status'] in ('ok','reset')
   if r['status']=='ok':
    assert all(type(r[k]) is bool for k in ('direction','hold','win'))
    assert r['reason'] in ('win','functional','slip','low','ik') and (r['reason']=='win')==r['win']
    if r['win']:assert r['hold'] and r['air']>=121 and r['peak']>=.1
    assert all(0<=x[0]<r['budget'] for x in r['log'])
   dig.update(data)
   samples[h][i]={k:r[k] for k in ('status','win','hold','direction','reason') if k in r}
  if final:assert len(samples[h])==n
 good={h:{i for i,r in samples[h].items() if r['status']=='ok' and r['direction']} for h in H}
 common=set.intersection(*good.values())
 def countobjects(ids):
  return dict(objects=len(ids),families=len({objs[i]['family'] for i in ids}),categories=len({objs[i]['cat'] for i in ids}))
 objs=list(map(json.loads,open('../'+s+'/panel.jsonl')))
 out=dict(roster=countobjects(range(n)),common_roster=countobjects(common),digest=dig.hexdigest(),hands={})
 for h in H:
  rows=list(samples[h].values())
  val=[r for r in rows if r['status']=='ok']
  keep=[r for r in val if r['direction']]
  opp=[r for r in val if not r['direction']]
  a=dict(done=len(rows),reset=len(rows)-len(val),valid=metric(val),opposite=metric(opp),correct=metric(keep),common=metric([samples[h][i] for i in common]),kept_roster=countobjects(good[h]))
  assert a['valid']['wins']==a['correct']['wins']+a['opposite']['wins']
  out['hands'][h]=a
  print(s,h,'done',len(rows),'reset',a['reset'],'opp',len(opp),'correct',a['correct']['wins'],len(keep),a['correct']['sr'],'all',a['valid']['wins'],len(val),a['valid']['sr'],'common',a['common']['wins'],len(common),flush=True)
 return out
def save(path,text):
 tmp=path.with_suffix('.new')
 tmp.write_text(text)
 tmp.replace(path)
y=dict(protocol_sha256=token,final=final)
for s,n in p['counts'].items():y[s]=splitreport(s,n)
pool.shutdown()
y['timestamp']=datetime.now().astimezone().isoformat()
save(D/('results.json' if final else 'progress.json'),json.dumps(y,indent=2)+'\n')
if not final:sys.exit(0)
def ratio(a):
 return f"{a['wins']:,}/{a['n']:,} ({100*a['wins']/a['n']:.2f}%)"
lines=['# 三手功能抓取全量评测','', '固定三手策略分别评测 8,000 件 train 物体、2,000 件 test 物体，每只手每件物体一次正式抓取。表中主指标先排除重置无效和抓取端方向判断相反的样本，再按严格功能抓取判据计算成功率。','',
'| 手 | Train 成功数 / 方向正确数 | Test 成功数 / 方向正确数 | Test 95% 区间 |',
'|---|---:|---:|---:|']
for h in H:
 a,b=(y[s]['hands'][h]['correct'] for s in ('train','test'))
 lines.append(f"| {h} | {ratio(a)} | **{ratio(b)}** | {b['wilson95'][0]}% – {b['wilson95'][1]}% |")
with (D/'summary.csv').open('w',encoding='utf-8-sig') as csvfile:
 w=csv.writer(csvfile)
 w.writerow('split hand roster resets direction_reversed reversed_successes retained wins sr_percent all_valid all_wins all_sr_percent common common_wins common_sr_percent low slip functional ik'.split())
 for s in p['counts']:
  a=y[s];r=a['roster'];c=a['common_roster']
  lines.extend(['',f"## {s.capitalize()} 的计数与剔除",'',f"共 {r['objects']:,} 件，涵盖 {r['categories']} 类、{r['families']:,} 个家族。三手共同方向正确且重置有效的物体共 {c['objects']:,} 件，涵盖 {c['categories']} 类。",'',
  '| 手 | 重置无效 | 方向反了 | 其中成功 | 全部有效样本成功率 | 三手共同方向正确子集 |',
  '|---|---:|---:|---:|---:|---:|'])
  for h in H:
   z=a['hands'][h];o=z['opposite'];m1=z['correct'];v=z['valid'];co=z['common']
   w.writerow([s,h,z['done'],z['reset'],o['n'],o['wins'],m1['n'],m1['wins'],m1['sr'],v['n'],v['wins'],v['sr'],co['n'],co['wins'],co['sr']]+[m1['reasons'].get(i,0) for i in ['low','slip','functional','ik']])
   lines.append(f"| {h} | {z['reset']} | {o['n']} | {o['wins']} | {ratio(v)} | {ratio(co)} |")
  lines.extend(['','### 方向正确时的失败原因','',
  '| 手 | 未抬高 10 cm | 抬高后未保持 1 秒 | 保持但未通过功能判据 | 无可执行轨迹 |',
  '|---|---:|---:|---:|---:|'])
  for h in H:
   reasons=a['hands'][h]['correct']['reasons']
   lines.append('| '+h+' | '+' | '.join(str(reasons.get(i,0)) for i in ['low','slip','functional','ik'])+' |')
lines.extend(['','## 评测条件与解读','',
 '- 采用 Isaac Sim 6.0 Kit 的 CPU PhysX。控制频率 120 Hz，物理频率 480 Hz。所有预演仅在点云重建的物体上进行。每次正式执行后均检查 PhysX 插件和 MuJoCo 加载状态。',
 '- 策略只使用 8,192 个仿真表面点、环境点云、关节状态和固定机器人标定与质量先验。真值网格、标签和位姿仅供评测器使用。',
 '- 延用 visual_review_v3 双视图复核标注，核对轴向及划分边界数值。若预测轴指向与标注工作端相反，则整条样本剔除，成功与失败一视同仁。方向一致仍可能存在语义或边界偏差。',
 '- 抬高至少 10 cm 并连续 121 个采样时刻满足抓取区手指接触力占比至少三分之二、无外部支撑、工作端不受接触或遮挡。方向正确但执行失败仍记为失败。',
 '- Train 含用于拟合和调参的样本，反映集合内表现。Test 与 train 按物体 ID、网格哈希和家族互斥。Test 包含上次报告中的 128 件，本次仍全量重新执行。区间为按物体计算的二项 Wilson 95% 区间，未校正家族相关性。',
 '- protocol.json 固定版本与数据范围，results.json 含汇总和逐组结果哈希，summary.csv 提供六组计数。原始分项保存在评测工作目录。',
 '- 本轮冻结文件 SHA-256 为 '+token+'。',''])
save(D/'README.md','\n'.join(lines).replace('延用','沿用'))
print('REPORT READY',flush=True)
