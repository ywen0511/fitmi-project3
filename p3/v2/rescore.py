"""Independent masks and scoring. A target may belong to several horizons."""
import numpy as np
from scipy.special import erf
from .data import Cohort

def check(ok,name):
    if not ok:raise ValueError(name)

def masks(d,people):
    out={}
    for i in people:
        r=d.rows[i]
        visits=np.unique(r[:,2])
        if len(visits)<=5:continue
        base=r[r[:,2]==visits[4]][-1,3]
        first=[(v,r[r[:,2]==v][0,3]-base) for v in visits[5:]]
        mapping={1:visits[5]}
        if len(visits)>=10:mapping[5]=visits[9]
        for h in (14,30):
            bucket=[v for v,t in first if h<=t<=h+7]
            if bucket:mapping[h]=bucket[0]
        for h,v in mapping.items():
            for k in np.where((r[:,2]==v)&(r[:,8]>=0))[0]:
                out[(int(i),h,int(k))]=r[k]
    return out

def expand(d,rows,people,legacy=False):
    expected=masks(d,people)
    seen=set();events={}
    for row in rows:
        i,h,k,j,y,mu,sd=row[:7]
        key=i,h,k
        check(key in expected and key not in seen,'target mask')
        seen.add(key)
        check(np.isfinite(row).all() and sd>0,'nonfinite forecast')
        check(y==expected[key][5] and j==expected[key][1],'wrong task or target')
        if (i,k) in events:check(events[i,k][3:7]==row[3:7],'inconsistent prediction')
        events[i,k]=row
    missing=expected.keys()-seen
    if missing:
        check(legacy and seen=={(i,max(a for p,a,b in expected if (p,b)==(i,k)),k) for i,h,k in expected},'missing targets')
    return [[i,h,k,*events[i,k][3:]] for i,h,k in expected]

def score(rows):
    a=np.asarray(rows,float)
    check(a.ndim==2 and a.shape[0]>0 and np.isfinite(a).all(),'nonfinite or empty')
    ans={}
    for h in np.unique(a[:,1]):
        r=a[a[:,1]==h]
        y,mu,sd=r[:,4:7].T
        check(np.all(sd>0),'nonpositive spread')
        e=abs(mu-y);z=e/sd
        crps=e*erf(z/np.sqrt(2))+sd*(np.sqrt(2)*np.exp(-.5*z*z)-1)/np.sqrt(np.pi)
        allvalues=np.column_stack((e**2,e,crps,z<=1.644854,3.289708*sd,z<=1.959964,3.919928*sd))
        patients=np.unique(r[:,0])
        x=np.stack([allvalues[r[:,0]==p].mean(0) for p in patients]).mean(0)
        x[0]=np.sqrt(x[0])
        ans[str(int(h))]=dict(n=len(r),patients=len(patients),**dict(zip('rmse mae crps coverage90 width90 coverage95 width95'.split(),x.tolist())))
    return ans

def agreement(a,b):
    check(a.keys()==b.keys(),'metric set')
    for key in a:
        if isinstance(a[key],dict):agreement(a[key],b[key])
        else:check(np.isclose(a[key],b[key],atol=1e-7,rtol=1e-6),'score mismatch')

def corrected(d,s,legacy=True):
    agreement(score(s['rows']),s['metrics']['table'])
    return score(expand(d,s['rows'],d.val,legacy))

def compare():
    from .runtime import load
    d=Cohort('inner')
    for m in [2,3,11]:
        old=[];new=[]
        for j in range(2):
            s=load(f'inner-{m}-{j}',True)
            old.append(s['metrics']['objective'])
            t=corrected(d,s)
            new.append((t['1']['rmse']+t['5']['rmse'])/2)
        print(m,int(np.argmin(old)),int(np.argmin(new)))
if __name__=='__main__':compare()
