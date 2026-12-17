"""Additional diagnostic only, preserving the original convergence decision."""
import numpy as np
import torch
from .runtime import load
from .data import Cohort

def run(c):
    d=Cohort('diagnostic')
    p,x=d.problem('P4C')
    from engine import VI
    from nuts_bridge import AffineTarget,potential_from_value_and_grad
    import jax,jax.numpy as jnp
    from numpyro.infer import NUTS
    original=load('posterior',True)
    ref=min(original['starts'],key=lambda v:v['curve'][-1][-1])
    q=VI(p,x);q.load_state_dict(ref['state'])
    target=AffineTarget(p,q)
    idx=np.array(original['indices'])
    cfg=c.job['settings']
    kernel=NUTS(potential_fn=potential_from_value_and_grad(target,p.dim),step_size=.05,
        adapt_mass_matrix=True,dense_mass=True,target_accept_prob=cfg['target'],max_tree_depth=cfg['max_depth'])
    z=np.random.default_rng(c.seed).normal(size=p.dim)*.1
    state=kernel.init(jax.random.PRNGKey(c.seed),num_warmup=cfg['warmup'],init_params=jnp.asarray(z))
    def serialize(state):
        leaves=jax.tree_util.tree_leaves(state)
        return [torch.tensor(np.asarray(v).copy()) for v in leaves]
    data=c.s
    if 'sampler' in data:
        state=jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(state),[jnp.asarray(a.numpy()) for a in data['sampler']])
    step=jax.jit(lambda s:kernel.sample(s,(),{}))
    samples=data.setdefault('draws',[])
    for j in range(data.get('step',0),cfg['warmup']+cfg['retained']):
        state=step(state)
        if j>=cfg['warmup']:
            v=target.decode(np.asarray(state.z))[idx]
            samples.append([*v.tolist(),float(state.accept_prob),int(state.num_steps),bool(state.diverging)])
        if (j+1)%5==0:
            data.update(step=j+1,sampler=serialize(state),examples=len(samples),lineage='independent dense adapted reference')
            c.poll(milestone=(j+1)%250==0)
    assert len(samples)==cfg['retained'] and np.isfinite(np.asarray(samples)).all()
    c.finish(dict(seed=c.seed,draws=len(samples),parameters=len(idx),divergences=sum(v[-1] for v in samples),
                  acceptance=float(np.mean([v[-3] for v in samples]))))
