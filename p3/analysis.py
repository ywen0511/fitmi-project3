"""Reconstruct all headline statistics from verified stage exports."""
from pathlib import Path
import json,numpy as np,pandas as pd,hashlib
from .study import metrics
from .protocol import validate
from scipy.stats import spearmanr
from .recovery import digest
import torch
MODELS=['P4C','P40','P4D','GRU','Transformer','Mamba-3','PatchTST','Chronos-2','Qwen3-8B']
SCHEDULE=MODELS[:7]+['equal','greedy','masked-PPO','recurrent-PPO','frozen']
def fit(i):return f'fit-{i}-v{2 if i==7 else 1}'
def stages():
 return ['pilot-smoke-v1','reference-v1','pilot-environments-v1']+[fit(i) for i in range(9)]+[f'cap-{i}-v1' for i in range(9)]+[f'eval-{i}-v1' for i in range(12)]
def ci(x):
 x=np.array(x);rng=np.random.default_rng(1701)
 v=x[rng.integers(0,len(x),(1000,len(x)))].mean(1)
 return [float(x.mean()),*np.quantile(v,[.025,.975]).tolist()]

def analyze(root,out):
 out.mkdir(parents=True,exist_ok=True)
 index={};timing=[]
 for stage in stages():
  f=root/stage/'restored'
  status=json.loads((f/'status.json').read_text())
  assert status['state']=='complete' and status['stage']==stage
  index[stage]=status
  for i in range(status['jobs']):
   b=f/'jobs'/str(i)
   result=json.loads((b/'outcome.json').read_text())
   assert result['commit']==status['commit'] and result['state']=='complete'
   timing.append(dict(stage=stage,job=i,wall_seconds=result['seconds'],gpu_hours=0))
   for file,sha in result['evidence'].items():assert digest(b/file)==sha
   if (b/'checkpoint.json').exists():
    for file,sha in json.loads((b/'checkpoint.json').read_text())['files'].items():
     assert digest(b/file)==sha
     if file.endswith('.pt'):assert torch.load(b/file,weights_only=True)
 pd.DataFrame(timing).to_csv(out/'costs.csv',index=False)
 (out/'index.json').write_text(json.dumps(index,indent=2))
 def folder(stage):return root/stage/'restored/jobs/0'
 forecast=[];fork=[];explain=[];learning=[];spread=[];ranks=[];mask=None
 for i,name in enumerate(MODELS):
  b=folder(fit(i));m=json.loads((b/'metrics.json').read_text());f=pd.read_csv(b/'predictions.csv')
  key=f[['person','task','h','day','y']].to_numpy()
  if mask is None:mask=key
  np.testing.assert_allclose(key,mask,rtol=0,atol=1e-10)
  recalculated=metrics(f)
  for h,g in recalculated['horizons'].items():
   np.testing.assert_allclose(g['rmse'],m['horizons'][h]['rmse'],atol=1e-10)
   forecast.append(dict(model=name,horizon=h,**g))
   spread.append(dict(model=name,horizon=h,crps=g['crps'],coverage90=g['cov90'],coverage95=g['cov95'],width90=g['width90'],width95=g['width95'],decomposition='model-based' if i<7 else 'unavailable'))
  c=folder(f'cap-{i}-v1');hist=pd.read_csv(c/'history.csv')
  if i<7:
   cap=json.loads((c/'capabilities.json').read_text())
   p=pd.DataFrame(cap['plans']);assert len(p)==30
   fork.append(dict(model=name,rank=p.rho.mean(),gain_difference_error=p.signed_error.mean(),regret=p.regret.mean()))
   for factor,vals in pd.DataFrame(cap['curves']).groupby('factor'):
    explain.append(dict(model=name,factor=factor,direction=vals.direction.mean(),response_error=vals.error.mean()))
   ll=pd.DataFrame(cap['learning'])
   pd.DataFrame(cap['spread']).assign(model=name).to_csv(out/f'draws-{i}.csv',index=False)
  else:
   why='Forecast-only interface cannot fork scheduled actions'
   fork.append(dict(model=name,unsupported=why));explain.append(dict(model=name,unsupported=why))
  hist['sq']=(hist.y-hist.pred)**2
  for (axis,cut,mode),g in hist.groupby(['axis','cut','mode']):
   q=dict(model=name,axis=axis,cut=cut,mode=mode,n=int(g.person.nunique()),rmse=np.sqrt(g.groupby('person').sq.mean().mean()))
   if i<7:
    v=ll[(ll.axis==axis)&(ll.cut==cut)&(ll['mode']==mode)]
    q.update(regret=v.regret.mean(),seconds=v.cost.mean(),regret_n=len(v))
   else:q.update(regret_reason=why,aggregate_inference_seconds=json.loads((c/'metrics.json').read_text())['seconds'])
   learning.append(q)
 for title,table in [('forecasts',forecast),('explainability',explain),('intervenability',fork),('learnability',learning),('diversability',spread)]:
  pd.DataFrame(table).to_csv(out/(title+'.csv'),index=False)
 frames=[]
 for i,name in enumerate(SCHEDULE):
  path=folder(f'eval-{i}-v1')/'results.jsonl'
  rows=[json.loads(x) for x in path.read_text().splitlines()]
  assert len(rows)==30
  for r in rows:
   a=validate(r['actions']);assert (a==a.astype(int)).all() and len(r['assessments'])==14
   assert r['noise']==[1701,r['person']] and r['violations']==0
  frames.append(pd.DataFrame(rows).set_index('person').sort_index())
  assert frames[-1].index.is_unique and frames[-1].index.equals(frames[0].index)
 stats=[]
 for group,idx in [('twin',range(7)),('policy',[0,7,8,9,10]),('sensitivity',[0,11])]:
  best=pd.concat([frames[i].gain for i in idx],axis=1).max(axis=1)
  for i in idx:
   a=frames[i];point,lo,hi=ci(a.gain-frames[0].gain)
   gain,gl,gh=ci(a.gain)
   stats.append(dict(comparison=group,method=SCHEDULE[i] if i else 'P4C-CEM',n=30,gain=gain,lower=gl,upper=gh,task=a.task.mean(),difference=point,paired_lower=lo,paired_upper=hi,regret=(best-a.gain).mean(),S1=a.S1.mean(),S2=a.S2.mean(),seconds=a.seconds.mean(),caps=a.caps.mean(),unused=a.unused.mean(),violations=int(a.violations.sum())))
 pd.DataFrame(stats).to_csv(out/'scheduling.csv',index=False)
 ff=pd.DataFrame(forecast);gains=np.array([x.gain.mean() for x in frames[:7]])
 for h in ['1','5','14','30']:
  scores=ff[ff.horizon==h].rmse.to_numpy()[:7]
  ranks.append(dict(metric='rmse_'+h,spearman=float(spearmanr(-scores,gains).statistic)))
 for label,values in [('intervention',pd.DataFrame(fork)['rank'][:7]),('explanation',-pd.DataFrame(explain).groupby('model').response_error.mean().reindex(MODELS[:7])),('diversability',-ff.groupby('model').crps.mean().reindex(MODELS[:7]))]:
  ranks.append(dict(metric=label,spearman=float(spearmanr(values,gains).statistic)))
 l=pd.DataFrame(learning)
 for axis in ['weeks','count']:
  v=l[(l.axis==axis)&(l['mode']=='updated')].groupby('model').rmse.mean().reindex(MODELS[:7])
  ranks.append(dict(metric='learning_'+axis,spearman=float(spearmanr(-v,gains).statistic)))
 pd.DataFrame(ranks).to_csv(out/'rank_agreement.csv',index=False)
 return stats,ranks
