"""Private stop/restart comparison in disposable storage."""
import os,sys,json,tempfile,torch
from pathlib import Path
from p3.v1.runtime import Cell
from p3.v1.grid import DIR
from p3.v1 import reference,posterior

def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    elif isinstance(a,torch.Tensor):torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
    else:assert a==b

def drill(key,run,cut=2):
    job=json.loads((DIR/'cells.json').read_text())[key]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        os.environ['P3_WORK']=tmp
        flag=root/'STOP'
        def instance(name):return Cell(job,root/name,root)
        c=instance('trial')
        poll=c.poll
        def stop(*args,**kwargs):
            nonlocal cut
            cut-=1
            if not cut:flag.touch()
            poll(*args,**kwargs)
        c.poll=stop
        try:run(c)
        except SystemExit as e:assert e.code==75
        else:raise AssertionError('missed stop')
        flag.unlink()
        retry=instance('trial')
        assert retry.last
        run(retry)
        full=instance('control')
        run(full)
        compare(retry.s,full.s)
        print(key,'restart reproduced',flush=True)
if __name__=='__main__':
    for k in sys.argv[1:]:
        drill(k,{'reference':reference.run,'posterior-check':posterior.run}[k],7 if k=='posterior-check' else 2)
