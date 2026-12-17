"""Fold-local conditional models. Frozen base weights stay outside all exports."""
from functools import lru_cache
from pathlib import Path
import json, os
import numpy as np
import torch
from scipy.optimize import minimize
from p3.study import prefix, history, Encoder, network_par
from p3.recovery import digest

ROOT = Path(__file__).resolve().parents[1]


def population(d):
    f = ROOT/'runs/map.pt'
    assert digest(f) == json.loads((ROOT/'plans/completion.json').read_text())['map_sha256']
    best = torch.load(f, weights_only=True)
    assert best['signature'] == d.signature and best['step'] == best['winner'].get('step', 10)
    w = best['weights']
    base = best['winner']['base']
    torch.testing.assert_close(base[:, :6], (w[:6] + w[11:131].reshape(20,6)).exp())
    tr = d.f[d.f.person.isin(d.train) & (d.f.episode>=0)]
    center = tr.groupby('person')[['dose_z','time_z']].mean().mean().to_numpy()
    return dict(base=base, between=w[9:11].clone(), prior=w[137:145].exp(),
                center=torch.tensor(center))


def personal(s,d,a):
    """Conditional MAP using revealed rows only, with the reference OU innovations."""
    base = s['base'].numpy().copy()
    if not len(a):
        return base
    center = s['center'].numpy()
    observed = a[a[:,8]>=0]
    shift = (observed[:,10:12]-center).sum(0)/(len(observed)+10)
    base[:,2] *= np.exp(shift @ s['between'].numpy())
    prior = s['prior'].numpy()
    def build(z):
        r = base.copy()
        r[:,:6] *= np.exp(z[:6])
        r[:,7:9] += z[6:]
        r[:,11] = r[:,3]*r[:,5]/2
        return r
    def objective(z):
        pred = history(a,build(z),len(a),d.mean,d.sd)[0]
        v = pred[:,1]
        return .5*np.sum((z/prior)**2)+np.sum(np.log(v)+.5*((a[:,5]-pred[:,0])/v)**2)
    fit = minimize(objective,np.zeros(8),method='L-BFGS-B',
                   bounds=[(-4*x,4*x) for x in prior],options={'maxiter':60})
    if not np.isfinite(fit.fun) or fit.fun>objective(np.zeros(8))+1e-7:
        raise ValueError('Conditional optimization failed')
    return build(fit.x)


def weights(repo):
    lock = (ROOT/'reports/bases.lock').read_text()
    rev = next(line.split()[1] for line in lock.splitlines() if line.startswith(repo+' '))
    path = Path(os.environ['P3_MODEL_CACHE'])/repo/rev
    for item in path.iterdir():
        if item.is_file():
            assert digest(item)+' '+item.name in lock
    return path


def qwen_inputs():
    return [()] + [(i,) for i in range(10)] + [(i,j) for i in range(10) for j in range(10)]


PROMPT = 'Task rate decile 0-9, higher is faster. Recent deciles from oldest to newest: {}. Next visit decile, one digit:'


def qwen_table(state,save):
    """Exact memoization over the finite, non-patient-specific input alphabet."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    path = weights('Qwen/Qwen3-8B')
    torch.set_num_threads(12)
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16).eval()
    ids = [tok.encode(str(i),add_special_tokens=False) for i in range(10)]
    assert all(len(v)==1 and tok.decode(v)==str(i) for i,v in enumerate(ids))
    queries = qwen_inputs()
    while len(state['lookup']) < len(queries):
        k = len(state['lookup'])
        prompts = [PROMPT.format(','.join(map(str,q)) or 'unknown') for q in queries[k:k+24]]
        batch = tok(prompts,padding=True,return_tensors='pt')
        with torch.inference_mode():
            logits = model(**batch,use_cache=False,logits_to_keep=1).logits[:,0,[x[0] for x in ids]].float()
        assert torch.isfinite(logits).all()
        state['lookup'].extend(logits.softmax(-1).tolist())
        save(False)
    torch.set_num_threads(1)


@lru_cache(maxsize=1)
def chronos(rev):
    from chronos import Chronos2Pipeline
    path = weights('amazon/chronos-2')
    assert path.name==rev
    return Chronos2Pipeline.from_pretrained(str(path),device_map='cpu',local_files_only=True)


def features(s,d,people,axis,cut):
    bins = s['bins'].numpy()
    qwen = s['name'].startswith('Qwen')
    if qwen:
        table = dict(zip(qwen_inputs(),s['lookup'],strict=True))
    rates = []
    for person in people:
        a = prefix(d.rows[person],axis,cut)
        for j,b in enumerate(bins):
            r = a[a[:,1]==j]
            if qwen:
                key = tuple(np.abs(r[-2:,5,None]-b).argmin(1))
                rates.append(np.dot(table[key],b))
            else:
                grid = np.full(64,np.nan,np.float32)
                grid[0] = b[4]
                for row in r:
                    lag = int(a[-1,3]-row[3])
                    if lag<63:
                        grid[-1-lag] = row[5]
                rates.append(grid)
    if not qwen:
        x, inverse = np.unique(np.nan_to_num(np.array(rates),nan=-1.),axis=0,return_inverse=True)
        x[x==-1.] = np.nan
        model = chronos(s['revision'])
        values = []
        with torch.inference_mode():
            for start in range(0,len(x),128):
                q,_ = model.predict_quantiles(torch.tensor(x[start:start+128])[:,None],
                                              prediction_length=1,quantile_levels=[.5])
                values.extend(float(row.flatten()[0]) for row in q)
        rates = np.array(values)[inverse]
    z = np.asarray(rates).reshape(-1,20)
    assert np.isfinite(z).all()
    return torch.tensor((z-bins[:,4])/np.maximum(.01,bins[:,8]-bins[:,1]),dtype=torch.float32)


def decode(s,x,w):
    # A task intercept and a forecast-dependent log loading for every dynamic parameter.
    b = s['base'].float()
    delta = w[0] + x[:,:,None]*w[1]
    core = b[:,:6]*torch.exp(2*torch.tanh(delta/2))
    return torch.cat([core,b[:,6:10].expand(len(x),-1,-1),torch.zeros_like(core[:,:,:1]),
                      (core[:,:,3]*core[:,:,5]/2).unsqueeze(-1)],2)


def daily(d,people,axis,cut):
    x = np.zeros((len(people),20,24,9),np.float32)
    for i,person in enumerate(people):
        a = prefix(d.rows[person],axis,cut)
        if not len(a):
            continue
        end = 7*cut if axis=='weeks' else a[-1,3]
        for r in a:
            lag = int(end-r[3])
            if lag>=24:
                continue
            v = x[i,int(r[1]),-lag-1]
            v[:] = (r[5],v[1]+r[4],np.log1p(r[6])/5,np.log1p(r[9]),r[10],r[11],r[12]/6,r[2]/20,1)
    return torch.from_numpy(x)


def adapted(s,d,people,axis='v',cut=5):
    if s['name']=='P4C-prefix':
        return np.stack([personal(s,d,prefix(d.rows[i],axis,cut)) for i in people])
    if s['name']=='PatchTST-daily':
        net = Encoder('PatchTST')
        net.load_state_dict(s['winner'])
        return network_par(net,daily(d,people,axis,cut),s['base'].float())
    return decode(s,features(s,d,people,axis,cut),s['winner']).double().numpy()
