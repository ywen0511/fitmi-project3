import os,json
from pathlib import Path
from p3.recovery import digest
from p3.v1.grid import DIR
root=Path(os.environ['P3_MODEL_CACHE'])
lock={}
for row in (DIR/'bases.lock').read_text().splitlines():
    k,v=row.split()
    if '/' in k:
        dest=root/k/v
        lock[dest]={}
    else:lock[dest][v]=k
assert len(lock)==2
for dest,files in lock.items():
    assert set(files)=={p.name for p in dest.iterdir() if p.is_file()}
    for name,h in files.items():assert digest(dest/name)==h,name
    index=dest/'model.safetensors.index.json'
    if index.exists():assert set(json.loads(index.read_text())['weight_map'].values())<=files.keys()
    print(dest.parent.name,len(files),'files verified')
