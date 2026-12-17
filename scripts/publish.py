"""Publish encrypted assets only to the designated project repository. Retry by rerunning."""
import tempfile
from seal import seal
import argparse,hashlib,json,os,re,shutil,subprocess,tarfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REPO="ywen0511/fitmi-project3"
REPO_ID=1499827552
LIMIT=256 * 1024**2
SAFE={".json",".jsonl",".csv",".tsv",".md",".txt",".npz",".npy",".parquet",".pt",".pth",".ckpt",".safetensors",".yaml",".yml",".pdf",".png",".svg",".toml",".gz"}
def sha(p):
    with p.open("rb") as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(2**20),b""): h.update(b)
        return h.hexdigest()

def run(*args):
    return subprocess.check_output(args,cwd=ROOT,text=True).strip()

def api(suffix=""):
    return json.loads(run("gh","api","--hostname","github.com","repos/"+REPO+suffix))

def guard():
    repo=api()
    if ((repo["full_name"], repo["id"], repo["fork"]) != (REPO, REPO_ID, False)
            or (repo["private"], repo["visibility"]) not in ((True, "private"), (False, "public"))):
        raise RuntimeError("Unexpected repository or visibility")
    if not repo.get("permissions",{}).get("push"):raise PermissionError("No push permission")

def release(*a):
    run("gh","release",*a,"--repo","github.com/"+REPO)

def pack(src,stage,tag,head,limit=LIMIT):
    if src.is_symlink() or not src.is_dir():raise ValueError("Expected an export folder")
    if not (src/"status.json").is_file():raise ValueError("Missing status.json")
    status=json.loads((src/"status.json").read_text())
    if status.get("state") not in ("complete","partial","failed","blocked","pilot"): raise ValueError("Explicit stage state required")
    if status.get("commit")!=head:raise ValueError("Export commit and checkout differ")
    stage.mkdir(parents=True,exist_ok=True)
    files={}
    with tarfile.open(stage/"bundle.tar","w",format=tarfile.PAX_FORMAT) as out:
        for path in sorted(src.rglob("*")):
            rel=path.relative_to(src)
            if path.is_symlink() or any(part.startswith('.') or not re.fullmatch(r'[A-Za-z0-9_+.=-]+',part) for part in rel.parts):
                raise ValueError("Unsafe export name or symlink: "+str(rel))
            if path.is_dir():continue
            if not path.is_file() or path.suffix.lower() not in SAFE or path.stat().st_nlink!=1:raise ValueError("Invalid export: "+str(rel))
            if path.name in ("episodes.npz","visits.npz","assessment.npz","p4c_reference.npz") or re.search(r"(?i)(password|token_secret|credential|id_rsa|api_key|private_key)",path.name):
                raise ValueError("Do not republish secrets or inputs")
            files[str(rel)]={"sha256":sha(path),"bytes":path.stat().st_size}
            info=tarfile.TarInfo(str(rel));info.size=path.stat().st_size;info.mode=0o600
            with path.open("rb") as f:out.addfile(info,f)
    bundle=stage/"bundle.tar";parts=[]
    with bundle.open("rb") as f:
        while f.tell()<bundle.stat().st_size:
            path=stage/("bundle.tar.part%04d"%len(parts))
            with path.open("wb") as o:
                remaining=limit
                while remaining:
                    data=f.read(min(2**20,remaining))
                    if not data:break
                    o.write(data);remaining-=len(data)
            parts.append(path)
    manifest=dict(tag=tag,commit=head,state=status["state"],files=files,tar_sha256=sha(bundle),
                  parts={p.name:{"sha256":sha(p),"bytes":p.stat().st_size} for p in parts})
    path=stage/"manifest.json"
    path.write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    bundle.unlink()
    return [*parts,path]

def publish(tag,paths,head):
    guard()
    if run("git","status","--porcelain","--untracked-files=no"):raise RuntimeError("Commit tracked changes before publishing")
    if api("/commits/"+head)["sha"]!=head:raise RuntimeError("Push the source commit first")
    if len(paths)>90:raise RuntimeError("Shard into releases of at most 89 parts each")
    with tempfile.TemporaryDirectory(dir=paths[0].parent, prefix=".sealed-") as tmp:
        encrypted = seal(paths, Path(tmp))
        _send_encrypted(tag, encrypted, head)


def _send_encrypted(tag, paths, head):
    if not paths or any(p.suffix != ".siv" for p in paths):
        raise ValueError("Only encrypted assets can be published")

    existing=json.loads(run("gh","api","--hostname","github.com","--paginate","--slurp","repos/"+REPO+"/releases?per_page=100"))
    matches=[r for page in existing for r in page if r["tag_name"]==tag]
    if len(matches)>1:raise RuntimeError("Ambiguous release")
    if not matches:
        guard()
        release("create",tag,"--target",head,"--draft","-t",tag,"-n","Encrypted research artifacts. Authorized project access only.")
        rid=json.loads(run("gh","release","view",tag,"--repo","github.com/"+REPO,"--json","databaseId"))["databaseId"]
    else:rid=matches[0]["id"]
    def assets():
        r=api("/releases/"+str(rid))
        if r["target_commitish"]!=head or r["tag_name"]!=tag:raise RuntimeError("Release target mismatch")
        return {a["name"]:(a["size"],a.get("digest")) for a in r["assets"]},r["draft"]
    expected={p.name:(p.stat().st_size,"sha256:"+sha(p)) for p in paths}
    actual,draft=assets()
    if any(expected.get(k)!=v for k,v in actual.items()):raise RuntimeError("Release collision. Use a fresh stage ID")
    if not draft and expected!=actual:raise RuntimeError("Refuse to alter a published release")
    for p in paths:
        if p.name in actual:continue
        for attempt in range(4):
            guard()
            try:release("upload",tag,str(p))
            except subprocess.CalledProcessError:
                if attempt==3:raise
                time.sleep(2**attempt)
            current,_=assets()
            if current.get(p.name)==expected[p.name]:break
            if p.name in current:raise RuntimeError("Asset digest mismatch")
    if assets()[0]!=expected:raise RuntimeError("Incomplete upload")
    if draft:
        guard()
        release("edit",tag,"--draft=false","--latest=false")
    if assets()!=(expected,False):raise RuntimeError("Release post-check failed")
    print("Verified https://github.com/"+REPO+"/releases/tag/"+tag)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage")
    parser.add_argument("--upload",action="store_true")
    a=parser.parse_args()
    if not re.fullmatch("[a-z][a-z0-9-]{1,60}",a.stage):parser.error("Use lowercase stage ID")
    os.umask(0o077)
    os.environ.update(GH_HOST="github.com",GH_REPO="github.com/"+REPO,GH_PROMPT_DISABLED="1",GH_NO_UPDATE_NOTIFIER="1")
    tag="results-"+a.stage
    folder=ROOT/"runs"/a.stage
    if folder.is_symlink() or (ROOT/"runs").is_symlink() or (folder/"upload").is_symlink():raise ValueError("Invalid workspace")
    head=run("git","rev-parse","HEAD")
    paths=pack(folder/"export",folder/"upload",tag,head)
    print("Packaged",len(paths)-1,"part(s) plus manifest")
    if a.upload:publish(tag,paths,head)
if __name__=="__main__":main()

