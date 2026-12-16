"""Step 1 copy of nuts_chain.py (unchanged file) with mass-matrix adaptation options: adapt (bool), dense (bool).
Identical otherwise; whitened coordinates are still the VI-affine ones, so decode() is unchanged."""
from nuts_bridge import potential_from_value_and_grad
import os,pickle,json,time
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp,numpyro
from numpyro.infer import NUTS

def save(path,value):
    path=Path(path);temporary=path.with_suffix(f'.{os.getpid()}.tmp')
    with temporary.open('wb') as f:pickle.dump(value,f,pickle.HIGHEST_PROTOCOL)
    os.replace(temporary,path)

def run_chain(evaluate,initial,dest,seed,warmup=500,samples=1000,target_id='',max_tree_depth=8,stop_paths=(),checkpoint_every=25,target_accept=.99,adapt=False,dense=False):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    assert warmup>0 and samples>0 and 0<target_accept<1
    config=dict(seed=seed,warmup=warmup,target_id=target_id,max_tree_depth=max_tree_depth,target_accept=target_accept,adapt_mass_matrix=adapt,dense_mass=dense,jax_version=jax.__version__,numpyro_version=numpyro.__version__,initial=np.asarray(initial).tolist())
    potential=potential_from_value_and_grad(evaluate,len(initial))
    kernel=NUTS(potential_fn=potential,step_size=.1,adapt_mass_matrix=adapt,dense_mass=dense,target_accept_prob=target_accept,max_tree_depth=max_tree_depth)
    state=kernel.init(jax.random.PRNGKey(seed),num_warmup=warmup,init_params=jnp.asarray(initial,dtype=jnp.float64))
    checkpoint=dest/'checkpoint.pkl';draws=[];stats=[];first=0;elapsed=0.
    if checkpoint.exists():
        previous=pickle.loads(checkpoint.read_bytes());assert previous['config']==config,'Resume target or sampler configuration changed'
        state=jax.tree_util.tree_map(jnp.asarray,previous['state']);draws=previous['draws'];stats=previous['stats'];first=previous['iteration'];elapsed=previous['seconds']
        assert first<=warmup+samples,'Requested fewer samples than already completed'
    step=jax.jit(lambda st:kernel.sample(st,(),{}));began=time.time()
    def persist(iteration,phase):
        total=elapsed+time.time()-began
        save(checkpoint,dict(config=config,state=jax.device_get(state),draws=draws,stats=stats,iteration=iteration,seconds=total))
        progress=dict(phase=phase,iteration=iteration,warmup=warmup,retained_draws=len(draws),requested_draws=samples,seconds=total,step_size=float(state.adapt_state.step_size),last_num_steps=int(state.num_steps),last_accept_probability=float(state.accept_prob),sampling_divergences=sum(int(row['diverging']) for row in stats))
        temporary=dest/f'progress.{os.getpid()}.tmp';temporary.write_text(json.dumps(progress,indent=2));os.replace(temporary,dest/'progress.json')
    for iteration in range(first,warmup+samples):
        if any(Path(path).exists() for path in stop_paths):persist(iteration,'stopped');return None
        state=step(state)
        if iteration>=warmup:
            draws.append(np.asarray(state.z));stats.append(dict(diverging=bool(state.diverging),accept_prob=float(state.accept_prob),num_steps=int(state.num_steps),potential_energy=float(state.potential_energy),energy=float(state.energy),step_size=float(state.adapt_state.step_size)))
        if (iteration+1)%checkpoint_every==0 or iteration+1==warmup+samples:persist(iteration+1,'warmup' if iteration+1<warmup else 'sampling')
    persist(warmup+samples,'completed')
    np.savez_compressed(dest/'draws.npz',whitened=np.asarray(draws),**{key:np.array([row[key] for row in stats]) for key in stats[0]})
    return np.asarray(draws),stats
