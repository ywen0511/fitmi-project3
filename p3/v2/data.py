"""Rebuild training scales and within-visit exposure for each distinct cohort."""
import hashlib
import numpy as np
import pandas as pd
from p3.cohort import load
from p3.splits import panel,study_split
from p3.study import Data as Table
from .grid import CFG


class Cohort:
    problem=Table.problem
    def __init__(self,role='inner',fold=None):
        d=load()
        self.names=list(d['task_names'])
        from p3.protocol import TASKS
        self.ids=np.array([self.names.index(t) for t in TASKS])
        if role in ('panel','inner','diagnostic','development','devworld'):
            train,self.val=panel(d)
            assert (len(train),len(self.val))==(160,51)
            if role!='panel':
                pool=np.random.default_rng(2701).permutation(train)
                train,self.val=np.sort(pool[:128]),np.sort(pool[128:])
                if role=='diagnostic':train=train[:24]
                if role=='devworld':train=train[:64]
                if role=='development':train=train[64:]
        else:
            assert fold in CFG["folds"]
            split=study_split(d,fold)
            train,self.val,self.test=split['train'],split['validation'],split['test']
            self.cases=self.test[d['in_a'][self.test]]
            assert (len(train),len(self.val),len(self.test),len(self.cases))==tuple(CFG["fold_counts"][str(fold)])
            if role in ('left','right'):
                train=np.array_split(np.random.default_rng(7101).permutation(train),2)[role=='right']
            if role=='environment':
                train=np.random.default_rng(3101).choice(train,len(train),replace=True)
        self.origin=train
        self.signature=hashlib.sha256(train.tobytes()+self.val.tobytes()).hexdigest()
        f=pd.DataFrame({k:v for k,v in load('visits').items() if k!='split_names'})
        if fold is None:
            f=f[f.person.isin(np.r_[train,self.val])].copy()
        f['v']=f.groupby('person').visit.rank(method='dense').astype(int)
        if role=='environment':
            group={i:a for i,a in f[f.person.isin(train)].groupby('person')}
            parts=[]
            for j,i in enumerate(train):
                a=group[i].copy()
                a['person']=j+2000
                a.loc[a.episode>=0,'episode']+=10000*(j+1)
                parts.append(a)
            f=pd.concat([f[~f.person.isin(train)],*parts],ignore_index=True)
            train=np.arange(2000,2000+len(train))
        self.train=np.sort(train)
        tr=f.person.isin(self.train)
        self.scale=f[tr].groupby('task').reps.quantile(.95).reindex(range(20)).values
        assert np.isfinite(self.scale).all() and self.scale.min()>0
        f['u']=f.reps/self.scale[f.task]
        group=f.groupby(['person','visit'],sort=False)
        totals=group.u.sum()
        prior=totals.groupby(level=0).cumsum()-totals
        f['prior']=np.repeat(prior.values,group.size().values)
        z=np.log1p(f[['prior','t']].values)
        self.mean=z[tr].mean(0)
        self.sd=z[tr].std(0)
        f['dose_z'],f['time_z']=((z-self.mean)/self.sd).T
        f['gap']=f.groupby(['person','task']).t.diff().fillna(0.)
        self.f=f
        self.rows={i:a.to_numpy(float) for i,a in f['person task v t u rate seconds prior episode gap dose_z time_z task_weekday'.split()].groupby('person')}
        self.role=role
        self.fold=fold
        self.preproc=dict(scale=self.scale.tolist(),mean=self.mean.tolist(),sd=self.sd.tolist(),split=self.signature)
        self.center=f[tr&(f.episode>=0)].groupby('person')[['dose_z','time_z']].mean().mean().to_numpy()


def split_rows(rows,axis='visits',limit=5):
    if axis=='observations':
        seen=np.flatnonzero(rows[:,8]>=0)
        n=0 if not limit else int(seen[limit-1])+1 if len(seen)>=limit else len(rows)
    elif axis=='weeks':n=int((rows[:,3]<limit*7).sum())
    else:n=int((rows[:,2]<=limit).sum())
    i=n
    while n and i<len(rows) and rows[i,2]==rows[n-1,2]:i+=1
    return rows[:n],i


def targets(rows,axis='visits',limit=5):
    prefix,start=split_rows(rows,axis,limit)
    if start>=len(rows) or axis=='visits' and (not len(prefix) or prefix[-1,2]<limit):return {}
    tail=rows[start:]
    answer={}
    for h in ([1,5,14,30] if axis=='visits' else [1]):
        if h<10:v=tail[0,2]+h-1
        else:
            first=np.r_[True,np.diff(tail[:,2])!=0]
            dt=tail[:,3]-prefix[-1,3]
            eligible=np.where(first&(dt>=h)&(dt<=h+7))[0]
            if not len(eligible):continue
            v=tail[eligible[0],2]
        idx=np.flatnonzero((tail[:,2]==v)&(tail[:,8]>=0))+start
        if len(idx):answer[h]=idx
    return answer
