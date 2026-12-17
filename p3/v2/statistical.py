"""Causal task baselines. x contains last, mask, gap, seconds, exposure, time, weekday,
cross-task prior, personal mean, task population mean, and response-by-action terms."""
import numpy as np
import torch
from numba import njit
from .data import split_rows,targets
from p3.v1.dynamics import scores


def population(d):
    tr=d.f[d.f.person.isin(d.train)&(d.f.episode>=0)]
    return tr.groupby('task').rate.mean().reindex(range(20)).to_numpy()


def vector(j,last,when,count,total,history,prior,clock,sec,weekday,pop):
    present=count[j]>0
    lag=last[j] if present else pop[j]
    gap=clock-when[j] if present else clock
    within=(total[j]+5*pop[j])/(count[j]+5)
    between=history[0]/(10+history[1])
    duration=np.log1p(sec/60)
    return [1.,lag,float(present),np.log1p(max(0.,gap)),duration,np.log1p(prior),np.log1p(clock),
            weekday/6,between,within,pop[j],lag-within,within-pop[j],duration*(lag-pop[j]),
            np.log1p(max(0.,gap))*(lag-pop[j]),duration*between,*np.eye(20)[j]]


def training(d,people,pop):
    x=[];y=[];owners=[];late=[];counts=[]
    for i in people:
        a=d.rows[i]
        last,when,count,total=np.zeros((4,20))
        hist=np.zeros(2)
        previous=-1
        for k,r in enumerate(a):
            if r[8]<0:continue
            j=int(r[1])
            if previous!=r[2]:
                previous=r[2]
                before=a[(a[:,2]<r[2])&(a[:,8]>=0)]
                hist=(np.sum(before[:,5]-pop[before[:,1].astype(int)]),len(before))
            x.append(vector(j,last,when,count,total,hist,r[7],r[3],r[6],r[12],pop))
            y.append(r[5]);owners.append(i);late.append(count[j]>=48);counts.append(count[j])
            last[j]=r[5];when[j]=r[3];count[j]+=1;total[j]+=r[5]
    return np.array(x),np.array(y),np.array(owners),sum(late),sum(v==0 for v in counts)


@njit(cache=True)
def trees(x,tree,offset):
    y=np.full(len(x),offset)
    for t in tree:
        for i in range(len(x)):
            k=0
            while t[k,0]>=0:
                k=int(t[k,0]) if np.float32(x[i,int(t[k,2])])<=t[k,3] else int(t[k,1])
            y[i]+=t[k,4]
    return y


def predict(m,x):
    kind=m['id']
    if kind==1:return x[:,1]
    if kind==2:return x@m['coef'].numpy()
    if kind==3:return trees(x,m['trees'].numpy(),m['offset'])
    if kind==11:
        center=x[:,10]+x[:,8]*m['between']+x[:,12]*m['personal']
        phi=np.exp(-np.expm1(x[:,3])/m['tau'])*x[:,2]
        return center+(x[:,1]-center)*phi+m['action']*x[:,4]
    raise ValueError('Unsupported statistical family')


def fit(d,kind,setting,seed=1701):
    pop=population(d)
    x,y,people,late,cold=training(d,d.train,pop)
    m=dict(id=kind,pop=torch.tensor(pop),preproc=d.preproc,setting=setting)
    if kind==2:
        # Alternating penalized least squares with patient intercept and action slope.
        _,i=np.unique(people,return_inverse=True)
        z=np.column_stack([np.ones(len(x)),x[:,4]])
        random=np.zeros((len(d.train),2))
        for _ in range(25):
            beta=np.linalg.solve(x.T@x+np.eye(x.shape[1])*setting,x.T@(y-(random[i]*z).sum(1)))
            residual=y-x@beta
            for j in range(len(d.train)):
                a=z[i==j]
                random[j]=np.linalg.solve(a.T@a+np.eye(2)*setting,a.T@residual[i==j])
        m.update(coef=torch.tensor(beta),random=torch.tensor(random))
    if kind==3:
        from sklearn.ensemble import GradientBoostingRegressor
        reg=GradientBoostingRegressor(n_estimators=setting,learning_rate=.05,max_depth=3,random_state=seed).fit(x,y)
        array=np.zeros((setting,15,5))
        for k,est in enumerate(reg.estimators_[:,0]):
            t=est.tree_
            array[k,:t.node_count]=np.column_stack([t.children_left,t.children_right,t.feature,t.threshold,.05*t.value[:,0,0]])
        m.update(trees=torch.tensor(array),offset=float(reg.init_.constant_[0,0]))
    if kind==11:
        from scipy.optimize import minimize
        def loss(theta):
            tau,b,p,a,noise,q=theta
            phi=np.exp(-np.expm1(x[:,3])/tau)*x[:,2]
            center=x[:,10]+x[:,8]*b+x[:,12]*p
            pred=center+(x[:,1]-center)*phi+a*x[:,4]
            v=noise**2+q**2*(1-phi**2)
            return .5*np.sum(np.log(v)+(y-pred)**2/v)+setting*(p*p+b*b)
        result=minimize(loss,[7.,.3,.3,.05,.2,.2],bounds=[(.05,1000),(-3,3),(-3,3),(-1,1),(.001,3),(.001,3)])
        m.update(zip(['tau','between','personal','action','noise','diffusion'],result.x.tolist()))
        m['converged']=bool(result.success)
    pred=predict(m,x)
    m['sd']=torch.tensor([max(.01,float(np.square(y[x[:,16+j]==1]-pred[x[:,16+j]==1]).mean()**.5)) for j in range(20)])
    return m,dict(eligible=len(y),late=int(late),cold=int(cold))


def forecast(m,d,i):
    rows=d.rows[i]
    target=targets(rows)
    if not target:return []
    prefix,n=split_rows(rows)
    pop=m['pop'].numpy()
    last,when,count,total=np.zeros((4,20))
    hist=np.zeros(2);prior=0.;current=0;pending=np.zeros(2);spent=0.
    ztz=np.eye(2)*max(1,m['setting']);zty=np.zeros(2)
    ans=[]
    mapping={int(idx):h for h,indices in target.items() for idx in indices}
    for k,r in enumerate(rows[:max(mapping)+1]):
        if current!=r[2]:
            hist+=pending;pending[:]=0;prior+=spent;spent=0.;current=r[2]
        j=int(r[1])
        v=np.array(vector(j,last,when,count,total,hist,prior,r[3],r[6],r[12],pop))
        mu=predict(m,v[None])[0]
        z=np.array([1.,v[4]])
        if m['id']==2:
            raw=mu
            mu+=z@np.linalg.solve(ztz,zty)
            if k<n and r[8]>=0:ztz+=np.outer(z,z);zty+=z*(r[5]-raw)
        sd=float(m['sd'][j])
        if m['id']==11:sd=float(np.sqrt(m['noise']**2+m['diffusion']**2*(1-np.exp(-2*np.expm1(v[3])/m['tau'])*v[2])))
        if k in mapping:ans.append([int(i),mapping[k],k,j,float(r[5]),float(mu),sd,float(r[4]),float(r[9]),int(v[2]==0)])
        y=r[5] if k<n else mu
        spent+=r[4] if k<n else np.clip(r[6]*mu/d.scale[j],0,2.073)
        if r[8]>=0:
            last[j]=y;when[j]=r[3];count[j]+=1;total[j]+=y
            pending+=[y-pop[j],1.]
    return ans


def evaluate(m,d,people):
    rows=[r for i in people for r in forecast(m,d,i)]
    table=scores(rows)
    return rows,dict(table=table,fallbacks=sum(r[-1] for r in rows),
        objective=float(np.mean([table[h]['rmse'] for h in ['1','5']])),crps=float(np.mean([v['crps'] for v in table.values()])))
