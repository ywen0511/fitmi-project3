"""Synthetic smoke test including recovery on Slurm. No patient records."""
import json,sys,os
from pathlib import Path
out=Path(os.environ['P3_EXPORT'])
job=json.loads(Path(sys.argv[1]).read_text())
(out/'metrics.json').write_text(json.dumps({'smoke':True,'seed':job['seed']}))
(out/'provenance.json').write_text(json.dumps({'data':'synthetic','worker':'smoke'}))

if os.environ.get("SLURM_JOB_ID") and os.environ["P3_STAGE"].startswith("pilot-smoke-"):
    from p3.recovery import Recovery
    Recovery(job).save({"synthetic": True, "step": 1},
                       lambda d: (d / "state.json").write_text('{"next": 2}'))
