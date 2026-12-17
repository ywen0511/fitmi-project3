import json,sys,os
from pathlib import Path
from importlib import import_module
from p3.v1.grid import DIR
from p3.v1.runtime import Cell
from p3.cohort import check_files
job=json.loads(Path(sys.argv[1]).read_text())
assert job==json.loads((DIR/'cells.json').read_text())[job['id']]
assert not any(os.environ.get(k) for k in ['P3_RELEASE_KEY_FILE','GH_TOKEN','GITHUB_TOKEN'])
check_files()
cell=Cell(job)
if cell.s.get('phase')=='complete':
    cell.finish(cell.s['metrics'])
else:
    kind=job['kind']
    module={'diagnostic':'posterior','panel':'train','environment':'train','fit':'train','tune':'train',
            'explain':'capability','intervene':'capability','learn':'capability','diverse':'capability',
            'policy':'schedule','cem':'schedule'}.get(kind,kind)
    import_module('p3.v1.'+module).run(cell)
