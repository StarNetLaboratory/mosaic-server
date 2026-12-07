# Standalone Python inference

Follow installation/README.md from the public source repository root. Provision the
pinned flagship as documented in docs/QUICKSTART.md; no weights are in a source clone.
Use a fresh environment without system-site-packages. The original research checkout,
training data and an inherited Conda environment are unnecessary.

```python
from mosaic_inference import MosaicModel
model = MosaicModel.from_bundle('/path/to/portable/skypatch100-v4-seed42-c2-50')
result = model.predict(
    {'LSST': {'bands': ['g','r','i'], 'values': [22.1,21.7,21.5], 'unit': 'mag_AB'}},
    ['redshift','sfh','SED',{'modality':'LSST','bands':['u','z','y']}],
    object_id='illustrative', return_normalized=True)
result.save('/path/to/private/output')
print(result.provenance['runtime'], result.provenance['warnings'])
```

For opt-in reproducibility, launch this script with both environment variables:
`MOSAIC_CPU_REPRODUCIBILITY=1 MKL_CBWR=AVX2 python example.py`.
See docs/CPU_REPRODUCIBILITY.md and docs/RESEARCH_PREVIEW.md. This constructed example
has no fabricated ground truth or calibrated uncertainty, and is not an observational
accuracy demonstration. Read NPZ with allow_pickle=False and retain metadata/flags.

## Official immutable model pin

Public model: https://huggingface.co/StarNetLaboratory/skypatch100-v4-seed42-c2-50

```bash
export MOSAIC_MODEL_REVISION=4b58e148e3ac1c2518398c6f54f943b199d60009
```

Trusted manifest SHA-256: `6656e5dc6b9b66dfb948430815d64aa8fffea52bb593b61941d76a3eb6667706`. The same values are recorded in
config/FLAGSHIP_PIN.json at the source repository root.
