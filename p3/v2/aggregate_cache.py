"""Restricted memoization of integrity checks and aggregate reports on immutable files."""
import json,os,tempfile,time
from pathlib import Path
from .grid import sha,RUN
from .milestone import restored
from .runtime import digest
from .rescore import check

def identity(path):
    s=path.stat()
    return (str(path),s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

def memo(source,context,compute):
    # This cache is never used by training, state loading, numerical replay
    # of an input, or the initial bilateral commitment.
    folder=Path(os.environ['V2_ROOT'])/'aggregate-cache'
    folder.mkdir(mode=0o700,exist_ok=True)
    stamp=identity(source)
    # Same-tick rewrites can share ctime, even on a nanosecond filesystem.
    # Never accept or create a memo while a file is recent.
    if time.time_ns()-stamp[-1]<60_000_000_000:
        value=compute()
        check(identity(source)==stamp,'file changed during aggregate read')
        return value
    key=sha(['v2',RUN,stamp,context])
    dest=folder/(key+'.json')
    if dest.is_file():
        record=json.loads(dest.read_text())
        value=record['value']
        check(record['seal']==sha([key,value]),'corrupt aggregate cache')
    else:
        value=compute()
        record=dict(value=value,seal=sha([key,value]))
        with tempfile.NamedTemporaryFile(dir=folder,mode='w',delete=False) as f:
            json.dump(record,f,allow_nan=False)
        os.replace(f.name,dest)
    check(identity(source)==stamp,'file changed during aggregate read')
    return value

def unchanged(k,expected):
    f=restored(k)
    result=memo(f,['integrity',expected],lambda:digest(f))
    check(result==expected,'changed restored artifact '+k)
    return result

def evidence(k,expected=None):
    from .lateverify import code
    root=Path(os.environ['V2_ROOT'])/'records'
    receipt=json.loads((root/(k+'.replayed')).read_text())
    r=json.loads((root/(k+'.json')).read_text())
    verified=json.loads((root/(k+'.verified')).read_text())
    check(r['status']=='complete' and verified['commit']==r['commit'],'unverified job')
    check(receipt['run']==RUN and receipt['verifier']==code(k) and receipt['result'],'invalid replay receipt')
    check(r['hash']==receipt['hash'] and (expected is None or expected==r['hash']),'stale receipt')
    unchanged(k,r['hash'])
    return receipt['result']

