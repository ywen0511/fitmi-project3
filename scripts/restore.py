"""Check a release against its manifest, then unpack into a new directory."""
import hashlib,json,tarfile,sys,shutil
from pathlib import Path
from publish import sha
from seal import cipher, read_asset
def restore(folder,dest,*,expected_manifest=None):
    encrypted = (folder / "manifest.json.siv").exists()
    if encrypted and (folder / "manifest.json").exists():
        raise ValueError("Mixed encrypted and plaintext manifest")
    if expected_manifest is not None and not encrypted:
        raise ValueError("Expected encrypted recovery assets")
    box = cipher() if encrypted else None
    manifest = read_asset(folder, "manifest.json", box)
    if expected_manifest is not None and hashlib.sha256(manifest).hexdigest() != expected_manifest:
        raise ValueError("Downloaded manifest differs from the original")
    data = json.loads(manifest)
    if dest.exists(): raise FileExistsError(dest)
    dest.mkdir(mode=0o700,parents=True)
    tar=dest/'_archive.tar'
    with tar.open('xb') as out:
        for name,spec in sorted(data['parts'].items()):
            if not name.startswith('bundle.tar.part') or Path(name).name!=name:
                raise ValueError("Invalid part name")
            chunk = read_asset(folder, name, box)
            if hashlib.sha256(chunk).hexdigest() != spec['sha256']:
                raise ValueError("Part verification failed")
            out.write(chunk)
            del chunk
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
if __name__ == "__main__":
    import os
    os.umask(0o077)
    restore(Path(sys.argv[1]), Path(sys.argv[2]))

