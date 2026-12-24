import hashlib,shutil,re,json,csv,sys,os
from pathlib import Path
from collections import Counter,defaultdict
a=Path('output/analysis/2026-11-17_main_supplement_audit')
paper=Path('github-release/CUG-JEPA/paper')
s=paper/'source'
fig=Path('docs/2026-12-22 fix/Figures')
r=fig/'08_r3_batch_overlap'
q=r/'QA'
tex=r/'source'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
rows=lambda f:list(csv.DictReader(f.open(encoding='utf-8-sig',newline='')))

import numpy as np, pickle,random, collections
from numpy.lib import NumpyVersion
import importlib
reconstruct=importlib.import_module('numpy._core.multiarray' if NumpyVersion(np.__version__) >= '2.0.0' else 'numpy.core.multiarray')._reconstruct
class StatesOnly(pickle.Unpickler):
 def find_class(self,mod,name):
  classes={('numpy.core.multiarray','_reconstruct'):reconstruct, ('numpy._core.multiarray','_reconstruct'):reconstruct, ('numpy','ndarray'):np.ndarray, ('numpy','dtype'):np.dtype, ('collections','OrderedDict'):collections.OrderedDict, ('torch._utils','_rebuild_tensor_v2'):lambda *args:None, ('torch.storage','_load_from_bytes'):lambda *args:None}
  return classes[mod,name]
def task(x,y):
 v=np.ascontiguousarray(np.concatenate([x.reshape(-1),y.reshape(-1)]))
 return hashlib.sha256(str(v.shape).encode()+v.dtype.str.encode()+v.tobytes()).hexdigest()
def write(name,items):
 with (q/name).open('w',encoding='utf8',newline='') as f:
  writer=csv.DictWriter(f,list(items[0])); writer.writeheader(); writer.writerows(items)
arch=Path('adajepa/output')
extra=arch/'2026-09-17_CUG_OldSeed_Supplement12'
m=json.loads((extra/'target_manifest.json').read_text('utf-8-sig'))['shapes']
raw=rows(a/'four_method_runs.csv')
historical={Path(e['path']):e['sha256'] for e in rows(a/'source_files.csv')}
ep={(e['batch'],e['shape'],int(e['seed']),e['method'],int(e['episode_1based'])):e for e in rows(a/'episodes.csv')}
seeds=(100,200,300,400,500)
seen={}; files=[]; success=Counter(); group=Counter(); counts={}; matched=0; allindices={}
for run in raw:
 b,h,sd,mt=run['batch'],run['shape'],int(run['seed']),run['method']
 folder=Path(run['stdout_and_planlog_files'].split(' | ')[-1]).parent
 cfg=folder/'.hydra/config.yaml'
 target=folder/'plan_targets.pkl'
 log=folder/'per_iter_logs.json'
 for f in (target,log,cfg):
  digest=sha(f)
  if f in historical:
   assert digest==historical[f]
   matched+=1
  files.append(f'{digest}  {f.relative_to(Path.cwd()).as_posix()}\n')
 with target.open('rb') as stream:
  content=StatesOnly(stream).load()
 ids=tuple(task(x,y) for x,y in zip(content['state_0'],content['state_g']))
 assert len(ids)==len(set(ids))==30
 assert seen.setdefault((h,b,sd),ids)==ids
 indices=random.Random(sd).sample(range(m[h]['source_segment_count']) if b=='main' else m[h]['selected_indices'],30)
 for idx,t in zip(indices,ids):
  assert allindices.setdefault((h,idx),t)==t
 steps=defaultdict(list)
 for rec in log.read_text(encoding='utf-8-sig').splitlines():
  item=json.loads(rec)
  steps[item['sample_idx']].append(item)
 assert set(steps)==set(range(30))
 n=0
 for j in range(30):
  zz=steps[j]
  assert [z['step'] for z in zz]==list(range(1,len(zz)+1)) and len(zz)<=30 and (zz[-1]['success'] or len(zz)==30)
  val=int(any(x['success'] for x in zz))
  if mt in ['ada','cug']:
   saved=ep[b,h,sd,mt,j+1]
   assert saved['task_id']==ids[j] and int(saved['success'])==val
  n+=val
 assert n==int(run['successes'])
 counts[h,b,sd,mt]=n
 success[b,mt]+=n;group[b,mt]+=30
assert len(counts)==72 and len(seen)==18 and len(set(allindices.values()))==len(allindices)
matches=[]; inventory=[]
for shape,details in m.items():
 assert sha(Path(details['source']))==details['source_sha256']
 assert sha(Path(details['subset']))==details['subset_sha256']
 sets={sd:set(seen[shape,'main',sd]) for sd in seeds}
 old=sets[100]|sets[200]; main=set.union(*sets.values())
 add=set(seen[shape,'supplement',100])
 for t in sorted(main&add):
  for sd in seeds:
   if t in sets[sd]:
    matches.append(dict(shape=shape,primary_seed=sd,primary_episode_1based=1+seen[shape,'main',sd].index(t),additional_seed=100,additional_episode_1based=1+seen[shape,'supplement',100].index(t),source_index_0based=next(i for (h,i),taskid in allindices.items() if t==taskid and h==shape),task_sha256=t))
 inventory.append(dict(shape=shape,primary_episodes=150,unique_primary=len(main),additional_episodes=len(add),shared_seed100_200=len(old&add),shared_all_five=len(main&add),new_pairs=len(add-main),unique_combined=len(main|add)))
print(inventory)
print('shared',[(x['shape'],x['primary_seed'],x['source_index_0based']) for x in matches])
print('successes',success)
primary=rows(arch/'2026-09-16_CUG_5Seed_Replication/run_summary.csv')
expanded=rows(arch/'2026-09-17_UQ5_CUG_Protocol/run_summary.csv')
addrows=rows(extra/'run_summary.csv')
common={(e['shape'],'main',int(e['seed']),e['method']):int(e['successes']) for e in primary}
uq={(e['shape'],'main',int(e['seed']),e['method']):int(e['successes']) for e in expanded}
more={(e['shape'],'supplement' if e['source']=='supplement' else 'main',int(e['configured_seed']),e['method']):int(e['successes']) for e in addrows}
assert common|more==counts and all(counts[k]==v for k,v in common.items()) and all(uq[k]==v for k,v in common.items())
assert len(common)==60 and len(more)==36 and len(uq)==135 and len(uq|more)==147
assert all(int(x['episodes'])==30 for x in expanded+addrows)
comp=next(x for x in rows(arch/'2026-09-17_09-04_Complete_Analysis/updated_core_comparisons.csv') if x['comparison']=='cug-ada')
assert abs((success['main','cug']+success['supplement','cug']-success['main','ada']-success['supplement','ada'])/540-float(comp['mean_difference']))<1e-12
print('checked',matched,'inputs against historical manifest;',len(counts)*30,'core episodes')
write('matched_tasks.csv',matches)
write('overlap.csv',inventory)
write('counts.csv',[dict(method=mt,batch=batch,successes=success[batch,mt],episodes=group[batch,mt]) for batch,mt in sorted(success)])
(q/'evidence.sha256').write_text(''.join(sorted(files)),encoding='utf8')
(q/'historical_comparison.json').write_text(json.dumps(comp,indent=2),encoding='utf8')
