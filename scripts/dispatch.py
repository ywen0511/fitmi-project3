"""Run one trusted, repo-local worker. Do not export stdout, tokens or tracebacks."""
import sys,subprocess,os,json,time,hashlib
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from publish import sha
from pathlib import Path
stage,index,worker=sys.argv[1:]
root=Path('runs')/stage
job=json.loads((root/'jobs.json').read_text())[int(index)]
export=Path(os.environ['P3_EXPORT'])
work=Path(os.environ['P3_WORK'])
payload=json.dumps(job,sort_keys=True)
(work/'job.json').write_text(payload)
start=time.time()
commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
ret=subprocess.run([sys.executable,worker,str(work/'job.json')]).returncode
required=['metrics.json','provenance.json']
if job.get('checkpoint',False):required+=['checkpoint.json']
missing=[s for s in required if not (export/s).is_file()]
for s in required:
    if s not in missing:
        if not isinstance(json.loads((export/s).read_text()),dict):missing.append(s)
if job.get("checkpoint") and not missing:
    entry=json.loads((export/'checkpoint.json').read_text())
    files=entry.get('files',{})
    if not files or not entry.get('reload_command'):
        missing.append('checkpoint manifest contents')
    for name,digest in files.items():
        path=(export/name).resolve()
        if not path.is_relative_to(export.resolve()) or not path.is_file() or sha(path)!=digest:
            missing.append('checkpoint integrity')
status=dict(index=int(index),state='complete' if ret==0 and not missing else 'failed',exit=ret,
            missing=missing,commit=commit,job_sha256=hashlib.sha256(payload.encode()).hexdigest(),
            seconds=round(time.time()-start,2))
(export/'outcome.json').write_text(json.dumps(status,indent=2))
sys.exit(0 if status['state']=='complete' else 1)

