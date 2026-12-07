"""Export a checksum-verified local linked bundle, without any network access.

Hardlinks are self-contained directory entries on the same filesystem; copy mode
is suitable for later transfer. Never use symlinks in exported bundles.
"""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def verify(root):
    m = json.loads((root / "manifest.json").read_text())
    for name, expected in m["assets"].items():
        if Path(name).name != name or sha(root / name) != expected:
            raise ValueError("Unsafe name or digest mismatch: " + name)
    return m


def export(source, destination, mode):
    source = Path(source).resolve()
    destination = Path(destination).absolute()
    if destination.exists():
        raise FileExistsError(destination)
    manifest = verify(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".mosaic-export-", dir=destination.parent))
    try:
        for name in manifest["assets"]:
            src = (source / name).resolve()
            if mode == "hardlink" and name == "model.safetensors":
                os.link(src, temp / name)
            else:
                shutil.copy2(src, temp / name)
        for name in ["README.md", "CITATION.cff", "RELEASE_STATUS.txt"]:
            if (source / name).is_file():
                shutil.copy2(source / name, temp / name)
        manifest["staging"] = "portable self-contained export; " + mode
        (temp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        verify(temp)
        assert not any(p.is_symlink() for p in temp.iterdir())
        os.rename(temp, destination)
    except BaseException:
        shutil.rmtree(temp)
        raise
    return destination


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("destination")
    p.add_argument("--mode", choices=["copy", "hardlink"], default="copy")
    a = p.parse_args()
    print(export(a.source, a.destination, a.mode))
