import json,sys,os
from pathlib import Path
from importlib import import_module
from p3.v2.grid import DIR,plan,registered
from p3.v2.runtime import Cell
from p3.cohort import check_files
job=json.loads(Path(sys.argv[1]).read_text())
assert job==registered()[job['id']]
assert not any(os.environ.get(k) for k in ['P3_RELEASE_KEY_FILE','GH_TOKEN','GITHUB_TOKEN'])
plan()
check_files()
c=Cell(job)
if c.s.get('phase')=='complete':c.finish(c.s['metrics'])
else:
    kind=job['kind']
    if kind=='reference':
        from p3.v1.reference import run
    else:
        modules={"partition":"partitions","fold":"folds","nuts":"nuts",'audit':'audit','decode':'decode','diagnostic':'posterior','development':'train','inner':'train','refit':'train','screen':'screen','native':'native','fixed':'fixed','milestone':'milestone','selection':'selection'}
        run=import_module('p3.v2.'+modules[kind]).run
    run(c)
