"""Retry transient NFS delayed-close errors in private disposable staging trees."""
import errno,runpy,shutil,sys,time
from pathlib import Path
original=shutil.rmtree
def remove(path,*args,**kwargs):
    for n in range(10):
        try:return original(path,*args,**kwargs)
        except OSError as e:
            if e.errno not in (errno.EBUSY,errno.ENOTEMPTY) or n==9:raise
            time.sleep(.25*(n+1))
shutil.rmtree=remove
if __name__=='__main__':
    sys.path.insert(0,str(Path.cwd()/'scripts'))
    runpy.run_path('scripts/v2_delivery.py',run_name='__main__')
