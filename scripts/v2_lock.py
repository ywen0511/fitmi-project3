"""Write candidate expansion and bilateral test lock only after independent verification."""
import sys,json
from p3.v2.grid import DIR,registered,sha
from p3.v2.milestone import restored
from p3.v2.selection import receipt
from p3.v2.folds import specification,check
from p3.recovery import digest

def immutable(name,data):
    path=DIR/name
    raw=json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if path.exists():
        check(path.read_text()==raw,'immutable lock changed')
    else:
        with path.open('x') as f:f.write(raw)
    print(name,sha(data))

def create(mode):
    receipt('milestone');receipt('selection')
    grid=specification()
    if mode=='expand':
        immutable('expanded.json',grid)
        return
    check(mode=='paired' and json.loads((DIR/'expanded.json').read_text())==grid,'uncommitted selection')
    import subprocess
    data=subprocess.check_output(['git','show','HEAD:plans/v2/expanded.json'])
    check(json.loads(data)==grid,'uncommitted manifest')
    gated={'0':{},'1':{}}
    for k,j in registered().items():
        if j['kind']!='fold' or j['access']!='development' or j['settings']['exclusion']:continue
        receipt(k)
        gated[str(j['settings']['fold'])][k]=digest(restored(k))
    check(all(gated.values()),'missing fold')
    immutable('paired.lock',dict(manifest=sha(grid),folds=gated))
if __name__=='__main__':create(sys.argv[1])
