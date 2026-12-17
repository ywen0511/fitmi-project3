"""Local handoff test. Does not submit jobs or publish any outputs."""
from pathlib import Path
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.umask(0o077)
cfg = json.loads(Path('config/experiment.json').read_text())
run_dir = ROOT / 'runs'
run_dir.mkdir(exist_ok=True)
prefix = 'preflight-' + secrets.token_hex(6)


def run(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def grid(kind):
    stage = prefix + '-' + kind
    run(sys.executable, 'scripts/grid.py', stage, kind)
    rows = json.loads((run_dir / stage / 'jobs.json').read_text())
    if kind != 'smoke':
        folds = [None] if kind == 'environments' else cfg['outer_folds']
        expected = {(m, f, s) for m in cfg[kind] for f in folds for s in cfg['seed']}
        assert len(rows) == len(expected)
        assert {(j['model'], j.get('fold'), j['seed']) for j in rows} == expected
    return stage


def main():
    for kind in ('environments', 'twins', 'policies'):
        grid(kind)
    stage = grid('smoke')
    folder = run_dir / stage
    for i in range(2):
        env = dict(os.environ, SLURM_ARRAY_TASK_ID=str(i), SLURM_SUBMIT_DIR=str(ROOT))
        run('bash', 'cluster/worker.sh', stage, 'tests/smoke_worker.py', env=env)
    run(sys.executable, 'scripts/finish.py', stage)
    run(sys.executable, 'scripts/restore.py', str(folder / 'upload'), str(folder / 'restored'))
    status = json.loads((folder / 'restored/status.json').read_text())
    assert status['state'] == 'complete' and status['jobs'] == 2
    (folder / 'export/jobs/0/metrics.json').write_text('{"altered":true}')
    proc = subprocess.run([sys.executable, 'scripts/finish.py', stage], capture_output=True)
    status = json.loads((folder / 'export/status.json').read_text())
    assert proc.returncode and status['state'] == 'partial' and status['failed_or_missing'] == [0]
    print('PASS local dispatch, aggregation, archive restore and post-dispatch tamper detection')
    print('No Slurm jobs or uploads performed. Job templates do not establish scientific coverage.')
    for name in ('fixed', 'environment', 'refit', 'twin', 'policy', 'evaluate', 'robustness', 'report'):
        path = Path('workers') / (name + '.py')
        print(path, 'present, requires validation' if path.is_file() else 'implementation needed')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Run without optimization")
    try:
        main()
    finally:
        for name in ('environments', 'twins', 'policies', 'smoke'):
            path = run_dir / (prefix + '-' + name)
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
