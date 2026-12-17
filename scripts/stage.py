import sys,json
from pathlib import Path
stage,grid,*keys=sys.argv[1:]
jobs=json.loads(Path('plans',grid+'.json').read_text())
root=Path('runs',stage);root.mkdir()
(root/'jobs.json').write_text(json.dumps([jobs[int(k)] for k in keys],indent=2))
