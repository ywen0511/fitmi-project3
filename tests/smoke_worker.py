"""Synthetic smoke test including recovery on Slurm. No patient records."""
import json,sys,os
from pathlib import Path
if sys.executable != os.environ['UCB_PYTHON'] or Path(sys.prefix).name != 'ucb_proj':
    raise SystemExit("Expected ucb_proj Python for this worker")
out=Path(os.environ['P3_EXPORT'])
job=json.loads(Path(sys.argv[1]).read_text())
(out/'metrics.json').write_text(json.dumps({'smoke':True,'seed':job['seed']}))
(out/'provenance.json').write_text(json.dumps({'data':'synthetic','worker':'smoke'}))

if os.environ.get("SLURM_JOB_ID") and os.environ["P3_STAGE"].startswith("pilot-smoke-"):
    import torch
    if os.environ.get('SLURM_JOB_NAME') != 'ucb_proj' or not torch.cuda.is_available():
        raise SystemExit("Check the Slurm job name and CUDA allocation in ucb_proj")
    print("Runtime:", sys.executable, "Slurm:", os.environ["SLURM_JOB_NAME"],
          "GPU:", torch.cuda.get_device_name(0), flush=True)
    from p3.recovery import Recovery
    Recovery(job).save({"synthetic": True, "step": 1},
                       lambda d: (d / "state.json").write_text('{"next": 2}'))
