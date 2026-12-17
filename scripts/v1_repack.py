"""Finalize a completed disjoint simulation without serializing its inference cache."""
from pathlib import Path
import json,os,sys,subprocess,torch,fcntl
from p3.v1.runtime import Cell,digest,dump
from p3.v1.grid import DIR,ROOT
from p3.recovery import verify

class Cache:
    pass

names={'p3.v1.neural.Response','torch.nn.modules.sparse.Embedding','torch.nn.modules.linear.Linear',
       'torch.nn.modules.activation.SiLU','torch.nn.modules.container.Sequential',
       'torch.nn.modules.normalization.LayerNorm','torch.nn.modules.rnn.GRU'}

def clean(src):
    assert set(torch.serialization.get_unsafe_globals_in_checkpoint(src))==names
    with torch.serialization.safe_globals([(Cache,n) for n in names]):
        state=torch.load(src,weights_only=True,map_location='cpu')
    s=state['payload']
    assert s['phase']=='complete' and set(s['comparisons'])=={'anchor','rival'}
    for role,entry in s['bank'].items():
        cache=entry['model'].pop('_net',None)
        if role!='anchor':
            assert isinstance(cache,Cache)
            from p3.v1.neural import Response
            model=entry['model']
            Response(model['name'],model['width'],model['dim']).float().load_state_dict(model['weights'])
    from p3.v1.analysis import outcomes
    from p3.v1.data import Cohort
    people=Cohort().cases
    for role,item in s['comparisons'].items():
        a=outcomes(item['rows'],people)
        assert abs(a[:,0].mean()-s['metrics'][role]['mean'])<1e-9
    return state


def main():
    base=Path(os.environ['UCB_PROJ_ENV']).parent
    k='control-disjoint'
    folder=base/'records-r1'
    lock=(folder/(k+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rec=folder/(k+'.json')
    row=json.loads(rec.read_text())
    assert row['status']=='failed' and not row['pid']
    assert ROOT==base/'revisions'/row['commit']
    job=json.loads((DIR/'cells.json').read_text())[k]
    f=ROOT/'runs'/job['stage']
    work=f/'work/0'
    export=f/'export/jobs/0'
    assert 'Unsupported global: GLOBAL p3.v1.neural.Response' in (work/'worker.log').read_text()
    env=dict(os.environ,P3_STAGE=job['stage'],P3_WORK=str(work),P3_EXPORT=str(export),P3_JOB_INDEX='0',CUDA_VISIBLE_DEVICES='')
    os.environ.update(env)
    from p3.recovery import Recovery
    r=Recovery(job)
    prev=r.latest()
    assert prev and digest(prev/'state.pt')==digest(export/'state.pt')
    state=clean(prev/'state.pt')
    assert state['signature']==[row['commit'],r.key,job['inputs'],job['config']]
    state['payload']['lineage']='disjoint fits. Cache removal script SHA256 '+digest(Path(__file__))
    target=work/'repacked.pt'
    torch.save(state,target)
    torch.load(target,weights_only=True,map_location='cpu')
    import shutil
    meta=json.loads((prev/'metrics.json').read_text())
    r.save(meta,lambda p:shutil.copyfile(target,p/'state.pt'))
    subprocess.run([sys.executable,'scripts/dispatch.py',job['stage'],'0','workers/v1.py'],check=True,env=env)
    subprocess.run([sys.executable,'scripts/finish.py',job['stage'],'--index-only'],check=True,env=env)
    import time
    row.update(status='complete',hash=digest(export/'state.pt'),updated=time.time(),reason='removed cached modules during checked export',elapsed=time.time()-row['started'])
    dump(rec,row)
    print('Disjoint comparisons verified and exported')


if __name__=='__main__':main()
