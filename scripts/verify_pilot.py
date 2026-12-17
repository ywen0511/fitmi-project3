"""Post-fit leakage, input integrity, loadability and state-replay audit."""
import time,sys
from p3.control import *
from p3.study import Data,history,forecast,metrics,Encoder,training_rows,neural_loss
from p3.cohort import check_files
from p3.recovery import Recovery,verify
from p3.analysis import MODELS
import pandas as pd
check_files()
d=Data(False)
assert len(d.cases)==30 and not set(d.train).intersection(d.test)
for i in range(7):
 f=checkpoint(i);ids=d.cases[:3]
 par=predict(f,d,ids)
 for person,r in zip(ids,par):
  a=d.rows[person];cut=int((a[:,2]<=5).sum())
  y=history(a,r,cut,d.mean,d.sd)[0]
  before=initial(d,person,r)
  old=a[cut:,4:6].copy()
  a[cut:,4:6]=1e6
  try:
   r2=predict(f,d,[person])[0]
   np.testing.assert_allclose(r,r2,rtol=1e-5,atol=1e-6)
   np.testing.assert_allclose(y,history(a,r,cut,d.mean,d.sd)[0],rtol=0,atol=0)
   np.testing.assert_equal(initial(d,person,r)[0],before[0])
  finally:a[cut:,4:6]=old
 # Verify paired trajectory replay after checkpoint reload.
 patient=predict(checkpoint(0),d,ids[:1])[0]
 actual=episode(d,ids[0],patient,par[0],'CEM-MPC')
 saved=json.loads(Path(f'runs/eval-{i}-v1/restored/jobs/0/results.jsonl').read_text().splitlines()[0])
 assert actual['actions']==saved['actions'] and actual['gain']==saved['gain']
 print(MODELS[i],'prefix and trajectory checks passed',flush=True)
for i in (9,10):
 b=Path(f'runs/eval-{i}-v1/restored/jobs/0')
 net=Policy(i==10)
 net.load_state_dict(torch.load(b/'state.pt',weights_only=True)['winner'])
 saved=json.loads((b/'results.jsonl').read_text().splitlines()[0])
 actual=episode(d,ids[0],patient,patient,'PPO',net)
 assert actual['actions']==saved['actions'] and actual['gain']==saved['gain']
 print('PPO trajectory replay passed',i)
