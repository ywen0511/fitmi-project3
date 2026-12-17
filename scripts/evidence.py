"""Verify each export at worker exit and again at stage finalization."""
import json
from pathlib import Path
from publish import sha


def read_object(path):
    try:
        if path.is_symlink() or not path.is_file():
            return {}
        obj = json.loads(path.read_text())
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}


def check_export(root, job):
    names = ['metrics.json', 'provenance.json']
    if job.get('checkpoint'):
        names.append('checkpoint.json')
    broken, hashes = [], {}
    for name in names:
        data = read_object(root / name)
        if not data:
            broken.append(name)
            continue
        hashes[name] = sha(root / name)
        if name != 'checkpoint.json':
            continue
        files = data.get('files')
        command = data.get('reload_command')
        if not isinstance(command, str) or not command.strip():
            broken.append('missing reload command')
        if not isinstance(files, dict) or not files:
            broken.append('empty checkpoint manifest')
            continue
        for rel, digest in files.items():
            p = Path(rel)
            if (p.is_absolute() or '..' in p.parts or str(p) != rel or
                    rel in (*names, 'outcome.json') or
                    any((root / parent).is_symlink() for parent in [p, *p.parents]) or
                    not (root / p).is_file() or not (root / p).stat().st_size or
                    sha(root / p) != digest):
                broken.append('checkpoint integrity')
    return broken, hashes
