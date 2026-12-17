"""Authenticated encryption of each Release asset including its manifest."""
import os
from pathlib import Path
import stat
import tempfile
from cryptography.hazmat.primitives.ciphers.aead import AESSIV

ROOT = Path(__file__).resolve().parents[1]
SUFFIX = ".siv"
CONTEXT = b"fitmi-project3:1499827552:release-v1"


def key_path():
    default = ROOT.parent / (".fitmi-release-" + str(os.getuid())) / "ucb_proj.key"
    path = Path(os.environ.get("P3_RELEASE_KEY_FILE", default))
    if (not path.is_absolute() or path.is_symlink() or path.resolve().is_relative_to(ROOT)):
        raise ValueError("Use an absolute coordinator key path outside the checkout")
    return path


def cipher(create=False):
    path = key_path()
    if create:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    parent = path.parent.stat()
    if parent.st_uid != os.getuid() or parent.st_mode & 0o077:
        raise PermissionError("Use an owner-only key directory (0700)")
    if create and not path.exists():
        # Atomic no-overwrite installation, even with concurrent stage monitors.
        with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
            tmp.write(AESSIV.generate_key(bit_length=512))
            tmp.flush()
            os.fsync(tmp.fileno())
            try:
                os.link(tmp.name, path)
            except FileExistsError:
                pass
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
        info = os.fstat(f.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_mode & 0o077 or info.st_size != 64):
            raise PermissionError("Invalid coordinator key. Restore the original 0600 key file.")
        return AESSIV(f.read())


def seal(paths, destination):
    # AES-SIV is deterministic so interrupted uploads can retry identical bytes.
    box = cipher(create=True)
    result = []
    for path in paths:
        target = destination / (path.name + SUFFIX)
        with target.open("xb") as f:
            f.write(box.encrypt(path.read_bytes(), [CONTEXT, path.name.encode()]))
        result.append(target)
    return result


def read_asset(folder, name, box):
    path = folder / (name + SUFFIX if box else name)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Invalid release asset")
    data = path.read_bytes()
    return box.decrypt(data, [CONTEXT, name.encode()]) if box else data


if __name__ == "__main__":
    cipher(create=True)
    print("Coordinator release key ready. Back it up in approved restricted storage outside Git.")
