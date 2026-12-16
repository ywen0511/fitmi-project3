"""Patient-disjoint splits. Read numeric arrays with pickle disabled."""
from pathlib import Path
import hashlib, json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
def config(name):
    return json.loads((ROOT/'config'/f'{name}.json').read_text())

def check_files(directory=ROOT/'data'):
    for file, spec in {**config('data'), **config('assessment')}.items():
        path = Path(directory)/file
        if path.stat().st_size != spec['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest()!=spec['sha256']:
            raise ValueError('Input failed checksum: '+file)

def load(name='episodes', directory=ROOT/'data'):
    with np.load(Path(directory)/(name+'.npz'),allow_pickle=False) as z:
        return dict(z)

def partitions(d,fold):
    if fold not in range(5):
        raise ValueError('Specify outer fold 0..4')
    f=d['fold']
    return dict(train=np.flatnonzero((f!=fold)&(f!=(fold+1)%5)),
                validation=np.flatnonzero(f==(fold+1)%5), test=np.flatnonzero(f==fold))

def episodes(d,people,legacy_train=False):
    """Restore the P2 structure. No padding is returned as measured performance."""
    out=[]
    for i in np.flatnonzero(np.isin(d['person'],people)):
        a,b=d['offset'][i:i+2]
        if legacy_train:
            n=d['a_train_count'][i]
            if not n: continue
            b=a+np.flatnonzero(d['block'][a:b]==0)[n-1]+1
        r={k:d[k][a:b] for k in ('t','dt','y','u','block','xo','xi')}
        ix=np.flatnonzero(r['block']==0)
        r.update(uid=int(d['person'][i]),task=str(d['task_names'][d['task'][i]]),
                 episode_id=int(i),obs_index=ix,n_obs=len(ix),train_n=len(ix),validation_n=0,test_n=0)
        out.append(r)
    return out

def verify():
    check_files()
    d=load()
    v=load('visits')
    h=load('p4c_reference')
    p=d['person']
    ob=d['block']==0
    assert d['offset'][0]==0 and d['offset'][-1]==2367642 and len(p)==9703
    assert len(np.unique(p))==1207 and ob.sum()==840274 and d['in_a'].sum()==146
    assert (d['a_train_count']>0).sum()==1877 and d['a_train_count'].sum()==231161
    assert np.array_equal(h['people'],np.flatnonzero(d['in_a']))
    assert np.array_equal(h['task_names'],d['task_names']) and h['draws'].shape==(4000,1313)
    assert np.isfinite(h['draws']).all()
    for j,key in enumerate(('kappa_dose_std','kappa_time_std'),7):
        r=config('p4c_summary')['summaries'][key]
        x=h['draws'][:,j]
        np.testing.assert_allclose([x.mean(),*np.quantile(x,[.025,.975])],[r['mean'],r['q025'],r['q975']],atol=1e-10,rtol=0)
    for f in range(5):
        parts=partitions(d,f)
        assert np.array_equal(np.sort(np.concatenate(list(parts.values()))),np.arange(1207))
    assert np.all(np.diff(d['offset'])>0)
    assert np.all(d['dt']>=0) and np.all(d['dt'][d['offset'][:-1]]==0)
    ok=v['episode']>=0
    ix=np.flatnonzero(ok)[np.lexsort((v['t'][ok],v['episode'][ok]))]
    repeated=np.repeat(np.arange(len(p)),np.diff(d['offset']))[ob]
    np.testing.assert_array_equal(v['episode'][ix],repeated)
    for k in ('person','task'):
        np.testing.assert_array_equal(v[k][ix],d[k][repeated])
    for a,b in [('t','t'),('rate','y')]:
        np.testing.assert_allclose(v[a][ix],d[b][ob],rtol=0,atol=1e-9)
    p95=np.array([config('covariates_A')['dose_p95'][str(k)] for k in d['task_names']])
    np.testing.assert_allclose(v['reps'][ix]/p95[v['task'][ix]],d['u'][ob],rtol=0,atol=1e-10)
    np.testing.assert_allclose(v['reps']/v['seconds'],v['rate'],rtol=0,atol=1e-9)
    assert len(v['person'])==987978 and np.all(np.diff(v['person'])>=0)
    first=np.unique(v['person'],return_index=True)[1]
    base=v['start_ns'][first][v['person']]/86400e9
    weekday=v['start_weekday'][first][v['person']]
    for key,name in [('task','t'),('start','start'),('end','end')]:
        day=v[key+'_day']
        np.testing.assert_array_equal((day+weekday)%7,v[key+'_weekday'])
        np.testing.assert_allclose(day+v[key+'_ns']/86400e9-base,v[name],rtol=0,atol=1e-9)
    study=load("assessment")
    assert study["performance"].shape==(312,10) and len(np.unique(study["person"]))==26
    assert np.isfinite(study["performance"]).all(1).sum()==155
    assert study["bridge_test"].shape==(689,) and len(np.unique(study["bridge_person"]))==24
    assert study["task_names"].tolist()==config("REWARD_SPEC_v3")["layers"]["reward_layer"]["J"]
    print('PASS: 1,207 people / 9,703 episodes / 840,274 observations / 987,978 visit-task rows / 4,000 posterior draws')
    print('Outer test sizes:',np.bincount(d['fold']),'A:',np.bincount(d['fold'][d['in_a']]))

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Remove -O for verification')
    verify()
