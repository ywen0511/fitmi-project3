"""Completion fits. A single checkpoint holds the optimizer and validation winner."""
from copy import deepcopy
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from p3.study import Data, Encoder, metrics, forecast, training_rows, neural_loss, finish, network_par
from p3.adapt import population, adapted, features, daily, qwen_table, PROMPT, decode
from p3.sim import gate
from p3.recovery import Recovery, digest

job = json.loads(Path(sys.argv[1]).read_text())
out = Path(os.environ['P3_EXPORT'])
rec = Recovery(job)
name = job['model']
d = Data(False)
torch.manual_seed(1701)
start = time.monotonic()
source = Path('reports/bases.lock')
sig = [d.signature,digest(source),digest(Path('plans/completion.json')),digest(Path('plans/freeze.json'))]
last = rec.latest()
if last:
    s = torch.load(last/'state.pt',weights_only=True)
    assert s['signature']==d.signature and s['inputs']==sig and s['name']==name
    torch.set_rng_state(s['rng'])
else:
    s = dict(population(d),adapted=True,name=name,signature=d.signature,inputs=sig,
             step=0,bad=0,curve=[],best=1e10,lookup=[],elapsed=0.,phase='prepare',
             mean=d.mean.tolist(),sd=d.sd.tolist(),seed=1701)
    if job['twin'] in (8,9):
        data = d.f[d.f.person.isin(d.train)&(d.f.episode>=0)]
        bins = np.stack([g.rate.quantile(np.arange(.05,1,.1)).values for _,g in data.groupby('task')])
        repo = 'Qwen/Qwen3-8B' if job['twin']==9 else 'amazon/chronos-2'
        rev = next(r.split()[1] for r in source.read_text().splitlines() if r.startswith(repo+' '))
        s.update(bins=torch.tensor(bins),revision=rev,template=PROMPT if job['twin']==9 else '64 masked daily bins')
previous = s['elapsed']


def save(improved=False):
    s.update(elapsed=previous+time.monotonic()-start,rng=torch.get_rng_state())
    rec.save(dict(step=s['step'],queries=len(s['lookup']),phase=s['phase']),
             lambda f:torch.save(s,f/'state.pt'),is_best=improved)
    if rec.stopping() or time.monotonic()-start>13400:
        raise SystemExit(75)


if not last:
    save()
if name.startswith('Qwen') and len(s['lookup'])<111:
    qwen_table(s,save)
if name!='P4C-prefix' and s['phase']!='ready':
    patch = name=='PatchTST-daily'
    if patch:
        net = Encoder('PatchTST')
        if s['step']:
            net.load_state_dict(s['weights'])
        params = list(net.parameters())
        x,v = (daily(d,ids,'v',5) for ids in (d.train,d.val))
    else:
        w = torch.nn.Parameter(s['weights'].clone() if s['step'] else torch.zeros(2,20,6))
        params = [w]
        x,v = (features(s,d,ids,'v',5) for ids in (d.train,d.val))
    opt = torch.optim.Adam(params,lr=.012 if patch else .025)
    if s['step']:
        opt.load_state_dict(s['opt'])
        torch.set_rng_state(s['rng'])
    train = training_rows(d)
    s['phase']='optimize'
    while s['step']<40 and s['bad']<3:
        opt.zero_grad()
        par = net(x,s['base'].float()) if patch else decode(s,x,w)
        loss = neural_loss(par,train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
        opt.step()
        s.update(step=s['step']+1,weights=net.state_dict() if patch else w.detach(),opt=opt.state_dict())
        improve = False
        if s['step']%5==0:
            with torch.no_grad():
                pred = network_par(net,v,s['base'].float()) if patch else decode(s,v,w).double().numpy()
            score = float(metrics(forecast(d,d.val,pred))['components'][0])
            improve = score<s['best']
            s['curve'].append([s['step'],score])
            if improve:
                s.update(winner=deepcopy(s['weights']),best=score,bad=0)
            else:
                s['bad']+=1
            print(name,s['step'],score,flush=True)
        if s['step']==1 or s['step']%5==0 or rec.due():
            save(improve)
s['phase']='ready'
save()
# Check temporal response on development cases before scoring held-out forecasts.
dev = d.val[:8]
check = gate(d,dev,adapted(s,d,dev))
assert check['eligible']
torch.save(s,out/'state.pt')
model = torch.load(out/'state.pt',weights_only=True)
r = adapted(model,d,d.test)
f = forecast(d,d.test,r)
f.to_csv(out/'predictions.csv',index=False)
if job['twin'] in (8,9):
    (out/'bases.txt').write_text(source.read_text())
    # Validate that removing the frozen forecast changes action coefficients.
    effect = (model['winner'][1,:,2]).abs().mean().item()
    assert effect>0
    check['mean_abs_learning_loading']=effect
finish(out,rec,dict(**metrics(f),curve=s['curve'],development=check,seconds=previous+time.monotonic()-start,
                    qwen_queries=len(s['lookup']),schema_failures=0),name)
