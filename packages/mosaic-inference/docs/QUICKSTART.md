# Python quickstart

Install using installation/README.md. Provision an approved local model directory;
no dataset, checkpoint-parent YAML, remote code, research checkout or Hub credentials
are needed at runtime. Publication scope and Apache-2.0 for MOSAIC software/weights are confirmed.

```bash
python scripts/export_bundle.py models/skypatch100-v4-seed42-c2-50 /path/to/portable/skypatch100-v4-seed42-c2-50
```

Default copy mode creates regular files. `--mode hardlink` avoids duplicate weight
storage on the same filesystem and also creates no symlinks; directory entries remain
valid if staging paths disappear. Treat shared inodes as immutable. A local linked
staging bundle is not a portable export.

```python
from mosaic_inference import MosaicModel, list_local_models
print(list_local_models('/path/to/portable'))  # metadata discovery, no model load
model = MosaicModel.from_bundle('/path/to/portable/skypatch100-v4-seed42-c2-50')
observed = {'LSST': {'bands': ['g','r','i'], 'values': [22.1,21.7,21.5], 'unit': 'mag_AB'}}
result = model.predict(observed,
    ['redshift','sfh','SED',{'modality':'LSST','bands':['u','z','y']}],
    object_id='illustrative', return_normalized=True)
result.save('/path/to/private/output')
print(result.predictions['redshift'], result.provenance['warnings'])
```

The same model stays resident for repeated calls. Targets select outputs after the
full 712-token sequence; fewer requested targets do not reduce model compute.
Observed/target bands must be disjoint. Never supply target-derived validity masks.

```python
objects = [
 {'object_id':'optical','observed':observed},
 {'object_id':'infrared','observed':{'WISE': {'bands':['W1','W2'],
     'values':[19.0,18.8], 'unit':'mag_AB'}}}]
batch = model.predict_batch(objects, ['redshift','sfh','SED'], batch_size=1)
batch.save('/path/to/private/batch')
```

Objects can have different observation sets but share requested targets. Preserve
input identifiers. Start with chunk size one; the MCP default ceiling is two.
Read exported arrays without pickle and metadata/provenance together:

```python
import json, numpy as np
from pathlib import Path
out = Path('/path/to/private/output')
with np.load(out/'predictions.npz', allow_pickle=False) as data:
    redshift = data['prediction__redshift']
    sfh = data['prediction__sfh']
    sed = data['prediction__SED']
metadata = json.loads((out/'metadata.json').read_text())
provenance = json.loads((out/'provenance.json').read_text())
ages = model.bundle.grids['sfh_age_gyr']
wavelength = model.bundle.grids['wave_rest']
print(metadata['LSST']['selected_bands'], provenance['warnings'])
```

Output columns follow selected order, not internal LSST z,g,r,y,u,i order.
Check flag arrays and warnings; all finite does not mean physically valid. The SED
is observed f_nu Jy versus rest Angstrom, already dimmed. Do not apply distance or
redshift factors again. Negative SFH values must remain visible and flagged.
See examples/scientific_examples.py for five complete input constructions.

## Official immutable model pin

Public model: https://huggingface.co/StarNetLaboratory/skypatch100-v4-seed42-c2-50

```bash
export MOSAIC_MODEL_REVISION=4b58e148e3ac1c2518398c6f54f943b199d60009
```

Trusted manifest SHA-256: `6656e5dc6b9b66dfb948430815d64aa8fffea52bb593b61941d76a3eb6667706`. The same values are recorded in
config/FLAGSHIP_PIN.json at the source repository root.
