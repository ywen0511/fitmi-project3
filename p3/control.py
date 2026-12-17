"""Weekly control. Only the evaluator has access to the patient and innovations."""
from p3.sim import *
from p3.study import torch,nn,Path,json,digest,predict,time
from functools import lru_cache
EQUAL=plans()[0]
CHOICES=plans()[:,:7].copy()
BETA=.185/pr.SD
def checkpoint(i):
 if i>=7:return Path(f"runs/close-fit-v1/restored/jobs/{i-7}/state.pt")
 f=Path(f'runs/fit-{i}-v1/restored/jobs/0/state.pt')
 if i==0:assert digest(f)==json.loads(Path('plans/freeze.json').read_text())['state_sha256']
 return f

@njit(cache=True)
def batch_value(p,total,t,mean,sd,candidates,start,greedy):
 results=np.empty(len(candidates))
 for i in range(len(results)):
  if not greedy:
   terminal,_,_=roll(p,total,t,mean,sd,candidates[i],start,True)
  else:
   x=p.copy();s=total
   for day in range(start,start+7):
    s,_=event(x,s,t+day,mean,sd,candidates[i,day],False)
    for j in range(10):x[j,10]*=np.exp(-1/x[j,3])
   terminal=x[:,0]+x[:,10]
  results[i]=(terminal*BETA).sum()
 return results

def plan(belief,total,t,d,day,rng,greedy=False):
 if greedy:
  opts=plans()
  return opts[batch_value(belief,total,t,d.mean,d.sd,opts,day,True).argmax(),day:day+7]
 # Multinomial CEM with exact integer weekly budgets, six active days.
 weeks=min(2,(168-day)//7)
 prob=np.full((weeks,6,10),.1);best=-np.inf
 for _ in range(2):
  a=np.repeat(EQUAL[None],64,0)
  x=a[:,day:day+weeks*7].reshape(64,weeks,7,10)
  for w in range(weeks):
   for k in range(6):x[:,w,k]=rng.multinomial(30,prob[w,k],size=64)
  values=batch_value(belief,total,t,d.mean,d.sd,a,day,False)
  elites=x[np.argsort(values)[-8:],:,:6]
  if values.max()>best:best=values.max();answer=x[values.argmax(),0].copy()
  prob=(elites.sum(0)+1)/250
 return answer

@njit(cache=True)
def advance(p,b,total,bt,t,day,a,mean,sd,noise,update):
 caps=0
 for k in range(7):
  for j in range(10):
   r=p[j];u=b[j]
   if a[k,j]>0 and update:
    sec=60*a[k,j]
    dose0=dose(sec,r[0]+r[10],r[1],r[9])
    pred=r[0]+r[10]+r[1]*dose0**.3
    y=pred+np.sqrt(r[4]**2+(r[6]*pred)**2)*noise[k,0,j]
    du=dose(sec,u[0]+u[10],u[1],u[9])
    estimate=u[0]+u[10]+u[1]*du**.3
    gain=u[11]/(u[11]+u[4]**2+(u[6]*estimate)**2)
    u[10]+=gain*(y-estimate);u[11]*=1-gain
  total,h=event(p,total,t+day+k,mean,sd,a[k],False);caps+=h
  bt,_=event(b,bt,t+day+k,mean,sd,a[k],False)
  for j in range(10):
   r=p[j];u=b[j]
   phi=np.exp(-1/r[3]);r[10]=phi*r[10]+np.sqrt(r[5]*r[3]/2*(1-phi**2))*noise[k,1,j]
   phi=np.exp(-1/u[3]);u[10]*=phi
   u[11]=phi**2*u[11]+u[5]*u[3]/2*(1-phi**2)
 return total,bt,caps

class Evaluator:
 def __init__(self,d,person,patient,twin,seed=1701,update=True):
  self.d=d;self.person=int(person);self.update=update
  self.p,self.total,self.t=initial(d,person,patient)
  self.b,self.bt,_=initial(d,person,twin)
  self.key=[seed,int(person)]
  rng=np.random.default_rng(self.key)
  self.p[:,10]+=rng.normal(size=10)*np.sqrt(self.p[:,11])
  self.offset=rng.normal()*4.07;self.noise=rng.normal(size=(182,2,10))
  self.y0=self.level();self.a=np.zeros((182,10),dtype=np.int64)
  self.caps=0;self.obs=[]
 def level(self):return self.p[:,0]+self.p[:,10]
 def assess(self,day):
  if day%14:return
  rng=np.random.default_rng(self.key+[day,2])
  y,score=pr.observe(self.level(),52+day/7,self.offset,rng)
  self.obs.append([day,*y.tolist(),float(score)])
  if day==182:return
  r=self.b
  if self.update:
   g=r[:,11]/(r[:,11]+pr.NOISE**2)
   r[:,10]+=g*(y-r[:,0]-r[:,10]);r[:,11]*=1-g
  self.total,_=event(self.p,self.total,self.t+day,self.d.mean,self.d.sd,self.a[day],True)
  self.bt,_=event(r,self.bt,self.t+day,self.d.mean,self.d.sd,self.a[day],True)
 def features(self,day):
  return np.r_[np.tanh((self.b[:,0]+self.b[:,10]-pr.MEAN)/pr.SD),np.tanh((np.array(self.obs[-1][1:11])-pr.MEAN)/pr.SD),day/168].astype(np.float32)
 def apply(self,day,a):
  assert np.all(a==np.floor(a))
  self.a[day:day+7]=a
  self.total,self.bt,h=advance(self.p,self.b,self.total,self.bt,self.t,day,self.a[day:day+7],self.d.mean,self.d.sd,self.noise[day:day+7],self.update)
  self.caps+=h
 def result(self):
  pr.validate(self.a)
  for day in (168,175):
   self.assess(day);self.apply(day,self.a[day:day+7])
  self.assess(182)
  dz=self.level()-self.y0
  task=float(pr.retained_gain(dz))
  gain=float(pr.score(self.level(),78,self.offset)-pr.score(self.y0,52,self.offset))
  return dict(person=self.person,noise=self.key,task=task,gain=gain,S1=float(pr.retained_gain(dz,'S1')+gain-task),S2=float(pr.retained_gain(dz,'S2')+gain-task),caps=self.caps,unused=4320-int(self.a.sum()),violations=0,actions=self.a.tolist(),assessments=self.obs)

class Policy(nn.Module):
 def __init__(self,recurrent):
  super().__init__()
  self.recurrent=recurrent
  self.body=nn.GRU(21,32,batch_first=True) if recurrent else nn.Sequential(nn.Linear(21,32),nn.Tanh())
  self.actor=nn.Linear(32,9);self.critic=nn.Linear(32,1)
  options=np.concatenate([CHOICES,np.full((1,7,10),7)])
  self.register_buffer('legal',torch.from_numpy((options.sum(2).max(1)<=60)&(options.sum((1,2))<=180)))
 def forward(self,x):
  h=self.body(x)[0] if self.recurrent else self.body(x)
  return torch.distributions.Categorical(logits=self.actor(h).masked_fill(~self.legal,-torch.inf)),self.critic(h).squeeze(-1)

def episode(d,person,patient,twin,method,policy=None,seed=1701,resume=None,boundary=None):
 start=time.monotonic();e=Evaluator(d,person,patient,twin,seed,method!='frozen')
 inputs=[]
 first=0
 if resume is not None:
  assert resume['key']==e.key and resume['method']==method
  first=resume['day']
  assert first in range(7,169,7)
  inputs=[np.array(x,dtype=np.float32) for x in resume['inputs']]
  for k,v in resume['state'].items():
   setattr(e,k,np.array(v) if k in ('p','b','a') else v)
 for day in range(first,168,7):
  e.assess(day)
  if method=='equal':a=CHOICES[0]
  elif policy is not None:
   inputs.append(e.features(day))
   with torch.no_grad():a=CHOICES[policy(torch.tensor(np.array(inputs))[None])[0].probs[0,-1].argmax().item()]
  else:
   a=plan(e.b,e.bt,e.t,d,day,np.random.default_rng([1701,int(person),day,3]),method=='greedy')
  e.apply(day,a)
  if boundary is not None:
   fields=('p','b','total','bt','obs','a','caps')
   state={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k in fields for v in [getattr(e,k)]}
   boundary(dict(key=e.key,method=method,day=day+7,state=state,inputs=[v.tolist() for v in inputs]))
 row=e.result();row.update(seconds=time.monotonic()-start,gpu_hours=0)
 return row

def update_ppo(d,policy,opt,people,params,step,twins=None):
 if twins is None:twins=params
 envs=[Evaluator(d,i,r,b,1701+step) for i,r,b in zip(people,params,twins)]
 x=[];act=[];old=[];vs=[];rewards=[]
 with torch.no_grad():
  for day in range(0,168,7):
   for e in envs:e.assess(day)
   x.append(np.array([e.features(day) for e in envs]))
   dist,v=policy(torch.tensor(np.stack(x,1)))
   action=dist.sample();old.append(dist.log_prob(action)[:,-1]);act.append(action[:,-1]);vs.append(v[:,-1])
   before=np.stack([e.level() for e in envs])
   for e,j in zip(envs,act[-1]):e.apply(day,CHOICES[j])
   rewards.append(pr.retained_gain(np.stack([e.level() for e in envs])-before))
  terminal=np.array([e.result()['task'] for e in envs])
  rewards[-1]+=terminal-np.sum(rewards,0)
  returns=torch.tensor(np.cumsum(np.stack(rewards)[::-1],0)[::-1].copy().T,dtype=torch.float32)
  x=torch.tensor(np.stack(x,1));act=torch.stack(act,1);old=torch.stack(old,1)
  adv=returns-torch.stack(vs,1);adv=(adv-adv.mean())/(adv.std()+1e-6)
 for _ in range(4):
  dist,v=policy(x);ratio=(dist.log_prob(act)-old).exp()
  loss=-torch.minimum(adv*ratio,adv*ratio.clamp(.8,1.2)).mean()+.5*(returns-v).square().mean()-.01*dist.entropy().mean()
  opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(policy.parameters(),.5);opt.step()
 return float(terminal.mean())
