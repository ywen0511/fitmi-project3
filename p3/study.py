"""Fold-local data and event dynamics. Rows within one visit share prior dose."""
import numpy as np, pandas as pd, torch, json, os, sys, hashlib,time
from pathlib import Path
from p3 import protocol as pr
from p3.cohort import load,config
from p3.splits import panel,study_split
from p3.recovery import Recovery,digest
from numba import njit
from torch import nn
from scipy.special import ndtr

class Data:
 def __init__(self,dev=True):
  d=load(); self.names=list(d['task_names']); self.ids=np.array([self.names.index(t) for t in pr.TASKS])
  if dev:self.train,self.val=panel(d)
  else:
   s=study_split(d,0); self.train,self.val,self.test=s.values()
   self.cases=self.test[d['in_a'][self.test]]
   assert len(self.cases)==30
  f=pd.DataFrame({k:v for k,v in load('visits').items() if k!='split_names'})
  f['v']=f.groupby('person').visit.rank(method='dense').astype(int)
  tr=f.person.isin(self.train)
  self.scale=f[tr].groupby('task').reps.quantile(.95).values
  assert len(self.scale)==20 and min(self.scale)>0
  f['u']=f.reps/self.scale[f.task]
  g=f.groupby(['person','visit'],sort=False)
  totals=g.u.sum()
  prior=totals.groupby(level=0).cumsum()-totals
  f['prior']=np.repeat(prior.values,g.size().values)
  z=np.log1p(f[['prior','t']].values)
  self.mean=z[tr].mean(0);self.sd=z[tr].std(0)
  f['dose_z'],f['time_z']=((z-self.mean)/self.sd).T
  f['gap']=f.groupby(['person','task']).t.diff().fillna(0)
  self.f=f
  self.rows={i:a.to_numpy(float) for i,a in f[['person','task','v','t','u','rate','seconds','prior','episode','gap','dose_z','time_z','task_weekday']].groupby('person')}
  self.signature=hashlib.sha256(self.train.tobytes()+self.val.tobytes()+self.scale.tobytes()+json.dumps(config('data'),sort_keys=True).encode()+Path(__file__).resolve().parents[1].joinpath('config/experiment.json').read_bytes()).hexdigest()
 def problem(self,name):
  from p3.refit import P4C,P40,P4D,neutral_state
  eps=[]
  for e,g in self.f[self.f.person.isin(self.train)&(self.f.episode>=0)].groupby('episode'):
   a=g.t.values;z=np.stack([np.ones(len(a)),g.dose_z,np.zeros(len(a)),g.time_z],1)
   eps.append(dict(uid=int(g.person.iloc[0]),task=self.names[g.task.iloc[0]],t=a,dt=np.diff(a,prepend=a[0]),xo=z,xi=z,
      block=np.zeros(len(a),np.int64),u=g.u.values,y=g.rate.values))
  p=dict(P4C=P4C,P40=P40,P4D=P4D)[name](eps)
  return p,p.initial(neutral_state(p))
 def features(self,people,axis='v',cut=5):
  x=np.zeros((len(people),20,24,9),np.float32)
  for i,person in enumerate(people):
   a=prefix(self.rows[person],axis,cut)
   for j in np.unique(a[:,1]).astype(int):
    r=a[a[:,1]==j][-24:]
    x[i,j,-len(r):]=np.column_stack([r[:,5],r[:,4],np.log1p(r[:,6])/5,np.log1p(r[:,9]),r[:,10:12],r[:,12]/6,r[:,2]/20,np.ones(len(r))])
  return torch.from_numpy(x)
def prefix(a,axis='v',cut=5):
 if axis=='count':return a[:cut]
 return a[a[:,2]<=cut] if axis=='v' else a[a[:,3]<cut*7]

# parameters are baseline, immediate effect, learning, decay, noise, diffusion,
# relative noise, practice slope, time slope, dose scale, prefix memory, variance.
@njit(cache=True)
def dose(sec,b,d,scale):
 if sec<=0 or b<=0:return 0.
 s=sec/scale
 if s*(b+d*2.073**.3)>=2.073:return 2.073
 lo=0.; hi=2.073
 for _ in range(24):
  m=(lo+hi)*.5
  if s*(b+d*m**.3)>m:lo=m
  else:hi=m
 return (lo+hi)*.5

@njit(cache=True)
def history(a,par,cut,mean,sd,update=True):
 p=par.copy()
 prev=np.zeros(20);total=0.;last=-1.;lag=0.
 out=np.zeros((len(a),4))
 for i in range(len(a)):
  j=int(a[i,1]);v=a[i,2];t=a[i,3];r=p[j]
  if v!=last:lag=total;last=v
  phi=np.exp(-(t-prev[j])/r[3]);prev[j]=t
  r[10]*=phi;r[11]=phi**2*r[11]+(1-phi**2)*r[5]*r[3]/2
  u=a[i,4] if i<cut else dose(a[i,6],r[0]+r[10],r[1],r[9])
  y=r[0]+r[10]+r[1]*u**.3
  var=r[4]**2+(r[6]*y)**2+r[11]
  out[i,0]=y;out[i,1]=np.sqrt(var);out[i,2]=r[11];out[i,3]=u
  if i<cut and update and a[i,8]>=0:
   gain=r[11]/var;r[10]+=gain*(a[i,5]-y);r[11]*=1-gain
  k=r[2]*np.exp(r[7]*(np.log1p(lag)-mean[0])/sd[0]+r[8]*(np.log1p(t)-mean[1])/sd[1])
  r[10]+=min(np.exp(1.5),max(np.exp(-12.),k))*np.sqrt(u)
  total+=u
 end=a[-1,3] if len(a) else 0.
 for j in range(20):
  r=p[j];phi=np.exp(-(end-prev[j])/r[3]);r[10]*=phi
  r[11]=phi**2*r[11]+(1-phi**2)*r[5]*r[3]/2
 return out,p,total,end

def initial(d,person,par,axis='v',cut=5,update=True):
 a=prefix(d.rows[person],axis,cut)
 _,r,total,t=history(a,par,len(a),d.mean,d.sd,update)
 return r[d.ids].copy(),total,t

def forecast(d,people,params,axis='v',cut=5,update=True):
 rows=[]
 for person,par in zip(people,params):
  a=d.rows[person];n=len(prefix(a,axis,cut))
  if len(a)<=n:continue
  t=a[n-1,3] if n else 0.
  b=a[n:]; v=b[:,2]; dt=b[:,3]-t
  out=history(a,par,n,d.mean,d.sd,update)[0][n:]
  for h in [1,5,14,30]:
   if h<10:idx=v[0]+h-1
   else:
    ok=np.where((dt>=h)&(dt<=h+7))[0]
    if not len(ok):continue
    idx=v[ok[0]]
   for l in np.where((v==idx)&(b[:,8]>=0))[0]:
    r=b[l];rows.append((person,h,int(r[1]),r[5],*out[l],r[4],r[9],r[6],r[3]))
 return pd.DataFrame(rows,columns='person h task y pred sigma latent_var predicted_dose actual_dose gap seconds day'.split())

def metrics(f):
 z=f.copy();e=z.pred-z.y
 z['sq']=e**2;z['ae']=abs(e);z['err']=e
 x=e/z.sigma
 z['crps']=z.sigma*(x*(2*ndtr(x)-1)+2*np.exp(-x*x/2)/np.sqrt(2*np.pi)-1/np.sqrt(np.pi))
 for c,q in [(90,1.644854),(95,1.959964)]:
  z['cov'+str(c)]=(abs(x)<=q).astype(float);z['width'+str(c)]=2*q*z.sigma
 m={}
 for h,g in z.groupby('h'):
  a=g.groupby('person').mean().mean()
  m[str(h)]=dict(n=int(g.person.nunique()),rows=len(g),rmse=float(np.sqrt(a.sq)),mae=a.ae,**a[['crps','cov90','cov95','width90','width95']].to_dict())
 w=1/z.groupby('person').person.transform('size')
 def std(y):return np.sqrt(np.average((y-np.average(y,weights=w))**2,weights=w))
 strat=z.groupby([z.actual_dose>.5,z.gap>7,z.person]).err.mean().groupby(level=[0,1]).mean()
 comp=[np.mean([m[str(h)]['rmse'] for h in pair]) for pair in [(1,5),(14,30)]]
 comp.extend([abs(std(z.pred)-std(z.y)),abs(np.average(z.cov90,weights=w)-.9),abs(strat).mean()])
 return dict(horizons=m,components=comp)

def mechanistic(p,x,d):
 r=np.zeros((20,12)); r[:,:6]=np.exp(x[:6]+x[p.tsl].reshape(-1,6));r[:,6]=np.exp(x[6])
 r[:,7:7+len(p.pop)]=x[p.psl];r[:,9]=d.scale;r[:,11]=r[:,5]*r[:,3]/2
 return r

class Encoder(nn.Module):
 """Infer action model parameters from a masked per-task prefix."""
 def __init__(self,name):
  super().__init__()
  self.patch=name=='PatchTST'
  self.trans=name in ('Transformer','PatchTST')
  self.mamba=name=="Mamba-3"
  self.embed=nn.Embedding(20,16)
  self.input=nn.Linear(36 if self.patch else 9,16)
  self.pos=nn.Parameter(torch.randn(24,16)*.02)
  self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(16,2,32,dropout=0,batch_first=True),2) if self.trans else nn.GRU(16,16,batch_first=True)
  if self.mamba:
   from .mamba import Mamba3
   self.enc=Mamba3()
  self.output=nn.Linear(16,6)
 def forward(self,x,base):
  z=x.reshape(-1,6 if self.patch else 24,36 if self.patch else 9)
  z=self.input(z)+self.pos[:z.size(1)]+self.embed.weight.repeat(len(x),1)[:,None]
  h=self.enc(z) if self.trans or self.mamba else self.enc(z)[0]
  delta=self.output(h[:,-1]).view(len(x),20,6)
  return torch.cat([base[:,:6]*torch.exp(2*torch.tanh(delta/2)),base[:,6:].expand(len(x),-1,-1)],2)

def training_rows(d):
 # Weighted teacher-forced state updates on completed training sets after visit five.
 f=d.f[d.f.person.isin(d.train)&(d.f.episode>=0)].sort_values(['episode','t'])
 f=f.groupby('episode').head(48)
 ids=f.groupby('episode').head(1)
 a=np.zeros((len(ids),48,7),np.float32)
 a[f.episode.factorize()[0],f.groupby('episode').cumcount()]=f[['u','gap','rate','v','dose_z','time_z','seconds']]
 return (torch.from_numpy(a),np.searchsorted(d.train,ids.person.values),ids.task.values)

def neural_loss(par,data):
 a,i,j=data
 r=par[i,j]
 b,D,k,tau,s,q,rel,dose_s,time_s,scale=r[:,:10].T
 u,gap,y,v,z,t,sec=a.permute(2,0,1)
 # Stable recurrence, all 20 tasks participate.
 m=0.;loss=0.;var=q*tau/2
 for h in range(a.shape[1]):
  phi=torch.exp(-gap[:,h]/tau)
  m=m*phi;var=var*phi.square()+q*tau/2*(1-phi.square())
  mu=b+m+D*u[:,h]**.3
  vs=s.square()+(rel*mu).square()+var
  res=y[:,h]-mu
  loss=loss+((res.square()/vs+vs.log())*(v[:,h]>5)).sum()
  m=m+var/vs*res+k*torch.exp(dose_s*z[:,h]+time_s*t[:,h])*u[:,h].sqrt()
  var=var*(1-var/vs)
 return loss/(v>5).sum()

def network_par(net,x,base):
 with torch.no_grad():
  r=net(x,base).double().numpy()
  r[:,:,11]=r[:,:,3]*r[:,:,5]/2
  return r

def fit(d,name,rec,out,anchor=None):
 start=time.monotonic()
 mech=name in ('P4C','P40','P4D')
 torch.manual_seed(1701)
 if mech:
  p,x=d.problem(name);w=nn.Parameter(torch.from_numpy(x));params=[w]
 else:
  net=Encoder(name);params=list(net.parameters())
  if anchor is None:
   anchor=np.tile([.25,.4,.03,60.,.15,.0008,.1,0.,0.,1.,0.,0.],(20,1));anchor[:,9]=d.scale
  base=torch.tensor(anchor,dtype=torch.float32)
  feat=d.features(d.train);vf=d.features(d.val);train=training_rows(d)
 opt=torch.optim.Adam(params,lr=.045 if mech else .012)
 best=1e10;step=0;bad=0;curve=[];winner=None
 last=rec.latest()
 if last:
  s=torch.load(last/'state.pt',weights_only=True)
  assert s['signature']==d.signature
  step,best,bad,curve,winner=s['step'],s['best'],s['bad'],s['curve'],s['winner']
  if mech:w.data.copy_(s['weights'])
  else:net.load_state_dict(s['weights'])
  opt.load_state_dict(s['opt']);torch.set_rng_state(s['rng'])
 while step<60 and bad<3:
  opt.zero_grad()
  if mech:
   loss,grad=p.objective(w.detach().numpy());grad[p.scale]=0
   w.grad=torch.from_numpy(grad)
  else:
   loss=neural_loss(net(feat,base),train);loss.backward()
   nn.utils.clip_grad_norm_(params,5.)
  opt.step(); step+=1
  improved=False
  if step%10==0:
   par=np.repeat(mechanistic(p,w.detach().numpy(),d)[None],len(d.val),0) if mech else network_par(net,vf,base)
   score=float(metrics(forecast(d,d.val,par))['components'][0]);curve.append([step,score])
   print(name,step,score,flush=True)
   if score<best:
    best=score;bad=0;improved=True
    winner={'base':torch.tensor(par[0])} if mech else {'base':base,'net':{k:v.clone() for k,v in net.state_dict().items()}}
   else:bad+=1
  pause=rec.stopping() or time.monotonic()-start>=13400
  if rec.due() or step%10==0 or pause:
   state=dict(step=step,curve=curve,weights=w.detach() if mech else net.state_dict(),opt=opt.state_dict(),best=best,bad=bad,winner=winner,rng=torch.get_rng_state(),signature=d.signature,name=name,mean=d.mean.tolist(),sd=d.sd.tolist())
   rec.save(dict(step=step,best=best),lambda f:torch.save(state,f/'state.pt'),is_best=improved)
   if pause:raise SystemExit(75)
 import shutil
 shutil.copyfile(rec.latest()/'state.pt',out/'state.pt')
 return curve,time.monotonic()-start

def predict(file,d,people,axis='v',cut=5):
 s=torch.load(file,weights_only=True,map_location='cpu')
 assert s['signature']==d.signature
 if s.get("adapted"):
  from .adapt import adapted
  return adapted(s,d,people,axis,cut)
 w=s['winner']
 if 'net' not in w:return np.repeat(w['base'].numpy()[None],len(people),0)
 net=Encoder(s['name']);net.load_state_dict(w['net'])
 return network_par(net,d.features(people,axis,cut),w['base'])

def finish(out,rec,values,model):
 (out/'metrics.json').write_text(json.dumps(values,indent=2,allow_nan=False))
 (out/'provenance.json').write_text(json.dumps(dict(commit=rec.commit,model=model,seed=1701,device='cpu')))
 if (out/'state.pt').exists():
  torch.load(out/'state.pt',weights_only=True)
  (out/'checkpoint.json').write_text(json.dumps(dict(files={'state.pt':digest(out/'state.pt')},reload_command='python -c "import torch; print(torch.load(\'state.pt\', weights_only=True).keys())"')))
