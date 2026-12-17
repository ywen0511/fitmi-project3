"""One scheduler/twin cell. Recovery at each PPO update and each paired patient."""
from p3.study import *
from p3.control import *
import shutil
job=json.loads(Path(sys.argv[1]).read_text());rec=Recovery(job);out=Path(os.environ['P3_EXPORT'])
d=Data(False);idx=job['twin'];method=job['method']
torch.manual_seed(1701);start=time.monotonic()
signature=[d.signature,digest(checkpoint(0)),digest(checkpoint(idx))]
state=dict(signature=signature,step=0,best=-1e20,rows=[],curve=[])
last=rec.latest()
if last:
 state=torch.load(last/'state.pt',weights_only=True);assert state['signature']==signature
def save(improved=False):
 def write(f):
  torch.save(state,f/'state.pt')
  if state['rows']:(f/'results.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in state['rows']))
 rec.save(dict(patients=len(state['rows']),step=state['step']),write,is_best=improved)
 if rec.stopping() or time.monotonic()-start>13400:raise SystemExit(75)
policy=None
if 'PPO' in method:
 policy=Policy(method=='recurrent-PPO');opt=torch.optim.Adam(policy.parameters(),lr=.004)
 if state['step']:
  policy.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);torch.set_rng_state(state['rng'])
 val=d.val[:20];vp=predict(checkpoint(0),d,val);vb=predict(checkpoint(idx),d,val)
 for step in range(state['step'],20):
  ids=np.random.default_rng([1701,step]).choice(d.train,32,replace=False)
  par=predict(checkpoint(0),d,ids)
  valtrain=update_ppo(d,policy,opt,ids,par,step,predict(checkpoint(idx),d,ids))
  score=float(np.mean([episode(d,i,p,b,method,policy)['gain'] for i,p,b in zip(val,vp,vb)]))
  improved=score>state['best']
  if improved:state.update(best=score,winner={k:v.clone() for k,v in policy.state_dict().items()})
  state.update(model=policy.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),step=step+1)
  state['curve'].append([step+1,valtrain,score]);save(improved)
 policy.load_state_dict(state['winner'])
patients=predict(checkpoint(0),d,d.cases);twins=predict(checkpoint(idx),d,d.cases)
for k in range(len(state['rows']),len(d.cases)):
 def boundary(cursor):
  state['cursor']=cursor
  if rec.due() or cursor['day']==7 and k==0:save()
 row=episode(d,d.cases[k],patients[k],twins[k],method,policy,resume=state.get("cursor"),boundary=boundary)
 state.pop("cursor",None)
 state['rows'].append(row);save()
 print(method,idx,k+1,round(row['seconds'],3),flush=True)
assert len({r['person'] for r in state['rows']})==len(d.cases)
if policy:
 shutil.copyfile(rec.latest()/'state.pt',out/'state.pt')
 policy.load_state_dict(torch.load(out/'state.pt',weights_only=True)['winner'])
(out/'results.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in state['rows']))
finish(out,rec,dict(n=len(d.cases),method=method,twin=idx,seconds=time.monotonic()-start,curve=state['curve'],**{k:float(np.mean([r[k] for r in state['rows']])) for k in ['gain','task','S1','S2','caps','unused','violations']}),method)
