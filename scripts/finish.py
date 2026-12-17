"""Index every job, including missing or timed-out jobs. Publish on completion."""
import argparse,json,sys,subprocess,re,hashlib
from pathlib import Path
from publish import ROOT,run
from evidence import check_export,read_object
parser=argparse.ArgumentParser()
parser.add_argument('stage')
mode=parser.add_mutually_exclusive_group()
mode.add_argument('--upload',action='store_true')
mode.add_argument('--index-only',action='store_true')
a=parser.parse_args()
if not re.fullmatch('[a-z][a-z0-9-]{1,60}',a.stage):parser.error('invalid stage')
folder=ROOT/'runs'/a.stage
out=folder/'export'
out.mkdir(parents=True,exist_ok=True)
jobs=json.loads((folder/'jobs.json').read_text())
if not jobs:raise ValueError("Empty job list")
head=run('git','rev-parse','HEAD')
bad=[]
for i,j in enumerate(jobs):
    file=out/'jobs'/str(i)/'outcome.json'
    d=read_object(file)
    errors,hashes=check_export(file.parent,j)
    h=hashlib.sha256(json.dumps(j,sort_keys=True).encode()).hexdigest()
    if (errors or d.get('evidence')!=hashes or d.get('index')!=i or d.get('exit')!=0 or
            d.get('commit')!=head or d.get('state')!='complete' or d.get('job_sha256')!=h):
        bad.append(i)
(out/'jobs.json').write_text(json.dumps(jobs,indent=2))
(out/'status.json').write_text(json.dumps(dict(state='partial' if bad else 'complete',commit=head,
            jobs=len(jobs),failed_or_missing=bad,stage=a.stage),indent=2))
cmd=[sys.executable,str(ROOT/'scripts/publish.py'),a.stage]
if a.upload:cmd.append('--upload')
if not a.index_only:subprocess.run(cmd,check=True)
if bad:raise SystemExit('Partial stage. Repair failed indices with a new stage ID: '+str(bad))

