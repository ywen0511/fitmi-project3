import os,json,sys
from pathlib import Path
import numpy as np
from p3 import protocol as p
from p3.pilot import reference
from p3.cohort import config
from p3.recovery import Recovery
job=json.loads(Path(sys.argv[1]).read_text())
rec=Recovery(job)
h,between=reference()
ids=[list(h['task_names']).index(t) for t in p.TASKS]
x=h['draws'][0]
u=x[145:].reshape(146,8)[:3]
base=x[:6]+x[11:131].reshape(20,6)[ids]+u[:,None,:6]
base[:,:,2]+=(between[:3]@x[9:11])[:,None]
w=config('word')
old=rec.latest()
rows=json.loads((old/'state.json').read_text()) if old else {}
for name in ('P0','P2'):
 if name in rows:continue
 a=p.fixed(name)
 assert a.sum()==(0 if name=='P0' else 4320) and not a[168:].any()
 state=np.zeros((3,10)); total=np.zeros(3); scores=[]; caps=0
 b,D,k,tau,_,_=np.moveaxis(np.exp(base),2,0)
 for day in range(183):
  state*=np.exp(-1/tau)
  for test in ([True] if day%14==0 else [])+([False] if day<168 else []):
   if test:scores.append(p.score(b+state,52+day/7))
   dose,hit=p.dose(np.full(10,.25) if test else a[day],b+state,D)
   z=(np.log1p(np.stack([total,total*0+day],1))-w['word_training_mean'])/w['word_training_sd']
   state+=k*np.exp((z*(x[7:9]+u[:,6:])).sum(1))[:,None]*np.sqrt(dose)
   total+=dose.sum(1); caps+=int(hit.sum())
 assert len(scores)==14 and np.isfinite(scores).all()
 rows[name]=dict(n=3,assessments=14,cap_hits=caps,mean_gain=float((scores[-1]-scores[0]).mean()))
 rec.save(rows,lambda d:(d/'state.json').write_text(json.dumps(rows)))
 if rec.stopping():sys.exit(75)
out=Path(os.environ['P3_EXPORT'])
(out/'metrics.json').write_text(json.dumps(rows))
(out/'provenance.json').write_text(json.dumps(dict(source=rec.commit,draw=0,historical=True)))
