"""Write deterministic independent job descriptions for one controlled stage."""
import sys,json,itertools,re
from pathlib import Path
root=Path(__file__).resolve().parents[1]
cfg=json.loads((root/'config/experiment.json').read_text())
stage,kind=sys.argv[1:3]
if not re.fullmatch('[a-z][a-z0-9-]{1,60}',stage): raise ValueError(stage)
if kind=='smoke': jobs=[dict(seed=i,checkpoint=False) for i in range(2)]
elif kind=='environments':
    jobs=[dict(kind=kind,model=m,split="development_panel_only",seed=s,checkpoint=True)
          for m,s in itertools.product(cfg[kind],cfg['seed'])]
else:
    models=cfg[kind]
    if kind not in ('environments','twins','policies'):raise ValueError(kind)
    jobs=[dict(kind=kind,model=m,fold=f,seed=s,checkpoint=kind!='policies' or m in ('masked-PPO','MPC-imitation-PPO','recurrent-PPO','hierarchical-PPO','policy-guided-MPC'))
          for m,f,s in itertools.product(models,cfg['outer_folds'],cfg['seed'])]
out=root/'runs'/stage/'jobs.json'
out.parent.mkdir(exist_ok=True,parents=True)
with out.open('x') as w:json.dump(jobs,w,indent=2)
print(len(jobs),'jobs in',out)

