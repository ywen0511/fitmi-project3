import numpy as np
from p3.study import dose,initial,njit,pr
def plans():
 a=np.repeat(pr.fixed('P2')[None],8,0).astype(np.int64)
 for j in range(7):
  for k in range(1,6):
   a[j+1,:168,(j+k)%10] -= 2*(np.arange(168)%7<6)
   a[j+1,:168,j] += 2*(np.arange(168)%7<6)
 for r in a:pr.validate(r)
 return a

@njit(cache=True)
def event(p,total,t,mean,sd,mins,test):
 hit=0;inc=0.
 for j in range(10):
  sec=15. if test else mins[j]*60.
  if sec<=0:continue
  r=p[j]
  u=dose(sec,r[0]+r[10],r[1],r[9])
  inc+=u;hit+=int(u>=2.073)
  k=r[2]*np.exp(r[7]*(np.log1p(total)-mean[0])/sd[0]+r[8]*(np.log1p(t)-mean[1])/sd[1])
  r[10]+=min(np.exp(1.5),max(np.exp(-12.),k))*np.sqrt(u)
 return total+inc,hit

@njit(cache=True)
def roll(state,total,t,mean,sd,a,start=0,after=False):
 p=state.copy();mx=0.;hits=0
 for day in range(start,182):
  if day%14==0 and not (after and day==start):
   total,h=event(p,total,t+day,mean,sd,a[day],True);hits+=h
  if day<168:
   total,h=event(p,total,t+day,mean,sd,a[day],False);hits+=h
  for j in range(10):
   r=p[j];r[10]*=np.exp(-1/r[3]);mx=max(mx,abs(r[0]+r[10]))
 return p[:,0]+p[:,10],mx,hits

def gate(d,people,params):
 peak=0.;resp=[];ps=plans()
 for i,r in zip(people,params):
  args=initial(d,i,r)
  x,m,_=roll(*args,d.mean,d.sd,ps[0]);y,n,_=roll(*args,d.mean,d.sd,ps[1])
  peak=max(peak,m,n);resp.append(np.linalg.norm(x-y))
 return dict(peak=float(peak),min_response=float(min(resp)),eligible=bool(peak<100 and min(resp)>1e-8 and np.isfinite(resp).all()))
