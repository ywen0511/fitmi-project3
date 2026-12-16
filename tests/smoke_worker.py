"""Offline dry run only. No patient records."""
import json,sys,os
from pathlib import Path
out=Path(os.environ['P3_EXPORT'])
job=json.loads(Path(sys.argv[1]).read_text())
(out/'metrics.json').write_text(json.dumps({'smoke':True,'seed':job['seed']}))
(out/'provenance.json').write_text(json.dumps({'data':'synthetic','worker':'smoke'}))

