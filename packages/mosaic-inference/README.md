# MOSAIC standalone inference

Version 0.2.0.dev1. Install the official Torch 2.6.0+cpu wheel and this project in a
fresh Python 3.11 Linux x86_64 environment. Complete provisioning utilities and CPU
locks are in the parent public server repository, not this wheel. See its README,
installation/README.md and docs/PYTHON_QUICKSTART.md.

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

## Scientific status and limitations

This checkpoint is a **simulation-trained research preview**. Its native synthetic
photometry and simulator-population prior do not establish calibrated inference on
real galaxies. The synthetic-to-observational domain gap remains unresolved: filter
responses/calibration, selection functions, dust/stellar-population assumptions,
measurement noise, redshift coverage and missingness can differ. Do not treat its
outputs as validated quantitative observational estimates or use them to support
precision cosmological/astrophysical claims without independent domain-specific
validation and calibration. No certified DEEP2/survey adapter or automatic SDSS,
CFHTLS, AB/Vega or native-filter substitution is supplied. Native LSST AB input
support is not an assertion of empirical accuracy on observed LSST galaxies.

Outputs are deterministic simulator-prior conditional reconstructions, not calibrated
posteriors or uncertainty distributions. Redshift/SFH/SED/missing-band examples are
illustrative. Negative/nonfinite outputs and scientific warning flags must be retained,
not clipped or repaired. SFH is SFR in Msun/yr on cosmic-age Gyr; future bins are
forecasts and their boundary can be unknown without observed redshift. SED is observed
f_nu in Jy on the frozen rest-frame Angstrom grid; do not dim or redshift it again.
Both stellar-mass scalars retain simulator_native units; exact historical state
provenance remains partial and state outputs are regressions, not probabilities.

## Numerical reproducibility

The verified dev2 interface preserves default CPU dispatch and adds an optional mode:
`MOSAIC_CPU_REPRODUCIBILITY=1 MKL_CBWR=AVX2` at process launch. It uses FP32 and scoped
math SDPA, verifies the actual MKL branch and records effective runtime provenance.
Intel uses AVX2 CNR; the tested AMD counterpart uses AUTO, explicitly reported with
a separate runtime warning. No strict Intel CNR-on-AMD claim is made.

Three illustrative conditioning requests (g/r/i, g/r with i hidden, and g/r/i fainter
by 0.5 mag) passed 67,620 paired NERSC/Phoenix physical/normalized comparisons with
zero violations at atol=1e-6, rtol=1e-5. Flags/scientific warnings match and the two
variants repeat exactly within each platform. This is numerical agreement, not a
scientific accuracy benchmark or universal cross-platform guarantee. Existing NERSC
single-call timing changes ranged from -5.61% to +2.35%; sparse/startup-sensitive
measurements do not establish overhead or performance guarantees.

The original frozen default-runtime acceptance failure is preserved: Phoenix had
seven physical/twelve normalized SFH violations. Under the matched recipe, canonical
normalized SFH still differs from the original frozen reference in nine NERSC and six
Phoenix bins. Matched-runtime agreement does not retroactively pass that reference.
Earlier independent CPU installations and actual stdio MCP inference succeeded on
NERSC and Phoenix. The new integrated public interface was tested on NERSC only;
its Phoenix evidence comes from the earlier diagnostic recipe, not a new-interface
Phoenix execution. See docs/CPU_REPRODUCIBILITY.md in the source repository.

## Frozen galaxy embeddings and reference retrieval

Version 0.2.0.dev1 adds `mosaic_inference.retrieval.embed_galaxies`,
`build_reference_index`, `load_reference_index`, and `search_reference_index`.
The encoder view uses an existing public `MosaicModel` instance without reloading
weights. Both established 768-dimensional pooling methods preserve their numerical
operations. See the public software repository's docs/RETRIEVAL.md for executable
examples, compatible conditioning, user-supplied properties and scientific limits.
No reference data, precomputed vectors or indices are distributed. Model weights,
scientific preprocessing, inverse transforms and the immutable model pin are unchanged.
