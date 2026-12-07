"""Download an immutable bundle, checksum-bound to an independently trusted manifest.
Canonical public repository: StarNetLaboratory/MOSAIC-SkyPatch100-v4.
Use the unchanged asset revision and manifest digest in config/FLAGSHIP_PIN.json.
"""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from export_bundle import verify

p = argparse.ArgumentParser()
p.add_argument("--repo", required=True)
p.add_argument("--revision", required=True)
p.add_argument("--manifest-sha256", required=True)
p.add_argument("--output", required=True)
a = p.parse_args()
if not re.fullmatch("[0-9a-f]{40}", a.revision):
    p.error("Require real full immutable Hub commit")
if not re.fullmatch("[0-9a-f]{64}", a.manifest_sha256):
    p.error("Require trusted full manifest SHA-256")
dest = Path(a.output).absolute()
if dest.exists():
    p.error("Output must not exist")
from huggingface_hub import hf_hub_download  # noqa: E402 - defer optional dependency until after CLI validation

manifest = Path(hf_hub_download(a.repo, "manifest.json", revision=a.revision))
if hashlib.sha256(manifest.read_bytes()).hexdigest() != a.manifest_sha256:
    raise ValueError("Untrusted manifest digest")
m = json.loads(manifest.read_text())
if m.get("model_id") != "skypatch100-v4-seed42-c2-50":
    raise ValueError("Initial public release permits only the flagship bundle")
dest.parent.mkdir(parents=True, exist_ok=True)
tmp = Path(tempfile.mkdtemp(prefix=".mosaic-download-", dir=dest.parent))
try:
    shutil.copy2(manifest, tmp / "manifest.json")
    for name in m["assets"]:
        if Path(name).name != name:
            raise ValueError("Unsafe asset name")
        shutil.copy2(hf_hub_download(a.repo, name, revision=a.revision), tmp / name)
    verify(tmp)
    tmp.rename(dest)
except BaseException:
    shutil.rmtree(tmp)
    raise
print(dest)
