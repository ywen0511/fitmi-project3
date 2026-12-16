"""Run the real handoff acceptance tests. No fitting, no network."""
import sys,subprocess,json,os,re
from pathlib import Path
root=Path(__file__).resolve().parents[1]
stage=sys.argv[1]
if not re.fullmatch('[a-z][a-z0-9-]{1,60}',stage):raise ValueError(stage)
os.umask(0o077)
def run(*args):
    return subprocess.check_output(args,cwd=root,text=True,stderr=subprocess.STDOUT).strip()
if run('git','status','--porcelain','--untracked-files=no'):raise ValueError('Commit tracked changes first')
commit=run('git','rev-parse','HEAD')
folder=root/'runs'/stage/'export'
folder.mkdir(parents=True,exist_ok=True)
evidence={}
for label,args in [('input_integrity',['p3.cohort']),('dynamics_parity',['p3.pilot']),('protocol',['unittest','discover','-s','tests','-v'])]:
    try:out=run(sys.executable,'-B','-m',*args)
    except subprocess.CalledProcessError as exc:print(exc.output);raise
    print(out)
    evidence[label]='pass'
(folder/'metrics.json').write_text(json.dumps(evidence,indent=2))
(folder/'status.json').write_text(json.dumps(dict(commit=commit,state='pilot',purpose='Input, legacy numerical parity and automation checks only. No new models trained.'),indent=2))

