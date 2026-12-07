"""Create a flagship-only public registry; internal multi-model mode is explicit."""
import argparse
import hashlib
import json
import os
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('models_root')
p.add_argument('registry')
p.add_argument('--include-internal', action='store_true', help='Internal research only: include all four models')
a = p.parse_args()
root = Path(a.models_root).resolve()
dest = Path(a.registry).absolute()
ids = ['skypatch100-v4-seed42-c2-50']
if a.include_internal:
    ids = [f'skypatch100-v4-seed{seed}-{policy}' for seed in [42, 43] for policy in ['c2-50', 'bernoulli']]
models = {}
for mid in ids:
    manifest = root / mid / 'manifest.json'
    if json.loads(manifest.read_text())['model_id'] != mid:
        raise ValueError('Model identity mismatch')
    models[mid] = {'bundle_path': os.path.relpath(manifest.parent, dest.parent),
                   'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest()}
dest.parent.mkdir(parents=True, exist_ok=True)
with dest.open('x') as f:
    json.dump({'models': models}, f, indent=2)
print(dest)
