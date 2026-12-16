"""Check a release against its manifest, then unpack into a new directory."""
import hashlib,json,tarfile,sys,shutil
from pathlib import Path
from publish import sha
def restore(folder,dest):
    data=json.loads((folder/'manifest.json').read_text())
    if dest.exists(): raise FileExistsError(dest)
    dest.mkdir(mode=0o700,parents=True)
    tar=dest/'_archive.tar'
    with tar.open('xb') as out:
        for name,spec in sorted(data['parts'].items()):
            f=folder/name
            if not name.startswith('bundle.tar.part') or Path(name).name!=name or sha(f)!=spec['sha256']:
                raise ValueError("Part verification failed")
            with f.open('rb') as x:shutil.copyfileobj(x,out)
    if sha(tar)!=data['tar_sha256']:raise ValueError("Archive checksum mismatch")
    with tarfile.open(tar,'r:') as t:
        if sorted(t.getnames())!=sorted(data['files']):raise ValueError("Unexpected members")
        for e in t:
            p=dest/e.name
            if not e.isfile() or '..' in Path(e.name).parts or Path(e.name).is_absolute():raise ValueError(e.name)
            p.parent.mkdir(parents=True,exist_ok=True)
            with t.extractfile(e) as inp,p.open('xb') as out:shutil.copyfileobj(inp,out)
            if sha(p)!=data['files'][e.name]['sha256']:raise ValueError(e.name)
    tar.unlink()
    print("Verified",len(data['files']),"files. Stage status:",data['state'])
if __name__=='__main__':restore(Path(sys.argv[1]),Path(sys.argv[2]))

