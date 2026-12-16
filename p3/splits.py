"""Declared study splits, including the independent environment selection panel."""
import numpy as np
from .cohort import load

def panel(d):
    rng=np.random.default_rng(1701)
    training,selection=[],[]
    for f in range(5):
        pool=np.flatnonzero((d['fold']==f)&(~d['in_a']))
        group=rng.permutation(pool)[:round(len(pool)*.20)]
        n=round(.75*len(group))
        training.extend(group[:n])
        selection.extend(group[n:])
    return np.sort(training),np.sort(selection)

def study_split(d,fold):
    if fold not in range(5): raise ValueError(fold)
    panel_people=np.concatenate(panel(d))
    dev=np.zeros(len(d['fold']),bool)
    dev[panel_people]=True
    test=(d['fold']==fold)&(~dev)
    val=(d['fold']==(fold+1)%5)&(~dev)
    return dict(train=np.flatnonzero(~(test|val)),validation=np.flatnonzero(val),test=np.flatnonzero(test))

if __name__=='__main__':
    data=load()
    p,q=panel(data)
    print('Panel training and selection:',len(p),len(q))
    tests=[]
    for fold in range(5):
        x=study_split(data,fold)
        assert np.array_equal(np.sort(np.concatenate(list(x.values()))),np.arange(1207))
        assert np.isin(np.r_[p,q],x['train']).all()
        tests.extend(x['test'])
        print(fold,{k:len(v) for k,v in x.items()},'A test',data['in_a'][x['test']].sum())
    assert len(set(tests))==len(tests) and len(tests)+len(p)+len(q)==1207
    assert data['in_a'][tests].sum()==146

