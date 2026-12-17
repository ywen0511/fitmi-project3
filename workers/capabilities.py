"""Controlled response, equal-budget forks, prefix adaptation and predictive spread."""
from p3.study import *
from p3.control import *
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
job=json.loads(Path(sys.argv[1]).read_text());rec=Recovery(job);out=Path(os.environ['P3_EXPORT'])
d=Data(False);i=job['twin'];file=checkpoint(i);ps=plans()
sig=[d.signature,digest(file),digest(checkpoint(0))]
last=rec.latest()
state=json.loads((last/'state.json').read_text()) if last else dict(signature=sig,plans=[],curves=[],learning=[],forecast=[],spread=[],completed=[])
assert state['signature']==sig

def save(mark):
 state['completed'].append(mark)
 rec.save(dict(done=len(state['completed'])),lambda f:(f/'state.json').write_text(json.dumps(state,allow_nan=False)))
 if rec.stopping():raise SystemExit(75)
def gains(init):
 r,s,t=init;start=r[:,0]+r[:,10]
 return np.array([pr.retained_gain(roll(r,s,t,d.mean,d.sd,a)[0]-start) for a in ps])
def explain(init):
 p,s,t=init;v=[]
 for mins,gap in [(0,1),(1,1),(3,1),(6,1),(3,7),(3,14),(3,30)]:
  r=p.copy();event(r,s,t,d.mean,d.sd,np.full(10,mins,np.int64),False)
  v.append(r[:,0]+r[:,10]*np.exp(-gap/r[:,3]))
 return np.stack(v)
real=predict(checkpoint(0),d,d.cases);tw=predict(file,d,d.cases)
for person,r,b in zip(d.cases,real,tw):
 mark='p'+str(person)
 if mark in state['completed']:continue
 actual=initial(d,person,r);belief=initial(d,person,b)
 a=gains(actual);x=gains(belief)
 state['plans'].append(dict(person=int(person),actual=a.tolist(),prediction=x.tolist(),regret=float(a.max()-a[x.argmax()]),rho=float(spearmanr(a,x).statistic),error=float(abs(pdist(a[:,None])-pdist(x[:,None])).mean()),signed_error=float(abs((a[:,None]-a)-(x[:,None]-x)).sum()/56)))
 y=explain(actual);z=explain(belief)
 for name,idx in [('dose',[0,1,2,3]),('rest',[2,4,5,6])]:
  dy=np.diff(y[idx],axis=0);dz=np.diff(z[idx],axis=0)
  state['curves'].append(dict(person=int(person),factor=name,truth=y[idx].tolist(),pred=z[idx].tolist(),direction=float((np.sign(dy)==np.sign(dz)).mean()),error=float(abs(dy-dz).mean())))
 save(mark)
if 'spread' not in state['completed']:
 f=pd.read_csv(file.parent/'predictions.csv')
 rng=np.random.default_rng(1701)
 for h,g in f.groupby('h'):
  latent=np.sqrt(g.latent_var.to_numpy()[:,None])*rng.normal(size=(len(g),128))
  measurement=np.sqrt(np.maximum(0,g.sigma**2-g.latent_var).to_numpy()[:,None])*rng.normal(size=latent.shape)
  draws=g.pred.to_numpy()[:,None]+latent+measurement
  for level in [.9,.95]:
   lo,hi=np.quantile(draws,[(1-level)/2,(1+level)/2],axis=1)
   v=pd.DataFrame(dict(person=g.person,cover=(g.y>=lo)&(g.y<=hi),width=hi-lo,latent=latent.std(1),noise=measurement.std(1)))
   state['spread'].append(dict(h=int(h),level=level,**v.groupby('person').mean().mean().to_dict()))
 save('spread')
for axis,cuts in [('count',[0,5,10,20]),('weeks',[0,2,4,8])]:
 for cut in cuts:
  for mode in ('frozen','updated'):
   mark=axis+str(cut)+mode
   if mark in state['completed']:continue
   people=[k for k in d.cases if len(prefix(d.rows[k],axis,cut))<len(d.rows[k])]
   start=time.monotonic();update=mode=='updated'
   pred=predict(file,d,people,axis,cut if update else 0)
   states=[initial(d,k,b,axis,cut,update) for k,b in zip(people,pred)]
   seconds=time.monotonic()-start
   target=predict(checkpoint(0),d,people,axis,cut)
   for k,init,q in zip(people,states,target):
    a=gains(initial(d,k,q,axis,cut));x=gains(init)
    state['learning'].append(dict(person=int(k),axis=axis,cut=cut,mode=mode,regret=float(a.max()-a[x.argmax()]),cost=seconds/len(people)))
   for k,b in zip(people,pred):
    a=d.rows[k];n=len(prefix(a,axis,cut));y=a[n:]
    sel=np.where((y[:,2]==y[0,2])&(y[:,8]>=0))[0]
    mu=history(a,b,n,d.mean,d.sd,update)[0][n:]
    for j in sel:
     state['forecast'].append([axis,cut,int(k),int(y[j,1]),mode,float(y[j,5]),float(mu[j,0])])
   save(mark)
pd.DataFrame(state.pop('forecast'),columns='axis cut person task mode y pred'.split()).to_csv(out/'history.csv',index=False)
(out/'capabilities.json').write_text(json.dumps(state))
finish(out,rec,dict(n=len(state['plans']),rank=float(np.mean([r['rho'] for r in state['plans']])),regret=float(np.mean([r['regret'] for r in state['plans']]))),str(i))
