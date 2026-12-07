# MOSAIC simulation-trained research preview

Independent public-source export of the standalone inference package, local CPU MCP
server and scientific skills. No model weights, research Git history, datasets,
trainer or data-generation pipeline is in this repository. Publication scope and Apache License 2.0 for MOSAIC software/flagship weights are
confirmed. The public source is https://github.com/StarNetLaboratory/mosaic-server.

## Installation and pinned flagship provisioning

From this repository root, create a fresh environment using
`bash installation/install_cpu.sh --source /path/to/new-venv`.
See installation/README.md. Source mode builds the embedded packages/mosaic-inference
and MCP projects; it does not assume wheels in the clone. Approved wheel distributions
are separate release assets: `--wheels /path/to/downloaded-wheels /path/to/new-venv`.

Use the published model repository StarNetLaboratory/skypatch100-v4-seed42-c2-50
and its recorded full commit SHA and use the trusted
manifest SHA-256 in config/FLAGSHIP_PIN.json with scripts/download_pinned_bundle.py.
An unset revision is deliberately not replaced with main or an invented commit.
Then run scripts/configure_registry.py on the local model-parent directory.
The exact commands are in docs/QUICKSTART.md and docs/MCP_QUICKSTART.md.

Set MOSAIC_REGISTRY_PATH, MCP_OUTPUT_ROOT and MOSAIC_INPUT_ROOT to approved local
paths and run `/path/to/new-venv/bin/python -m mcp_server --transport stdio`.
For an MCP client's server environment, optional mode requires both
MOSAIC_CPU_REPRODUCIBILITY=1 and MKL_CBWR=AVX2 before Python starts.
Discover models, describe the contract, load a scientific skill, then compute.
The trusted public registry contains the flagship only. Software support for approved
internal identifiers is retained, but no other weights or control-model bundles ship.

Python users import MosaicModel from mosaic_inference and load the portable model
bundle. See packages/mosaic-inference/README.md and docs/PYTHON_QUICKSTART.md.
Runtime never needs the original research repository, an existing Conda environment,
training files, private datasets or network access after approved assets are provisioned.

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

## Official public release identity

Source: https://github.com/StarNetLaboratory/mosaic-server

Model: https://huggingface.co/StarNetLaboratory/skypatch100-v4-seed42-c2-50

Immutable model revision: `4b58e148e3ac1c2518398c6f54f943b199d60009`

Trusted manifest SHA-256: `6656e5dc6b9b66dfb948430815d64aa8fffea52bb593b61941d76a3eb6667706`

MOSAIC-specific software and flagship weights: Apache License 2.0; third-party
notices retain their original scope. Final citation/contributor/HEP-KE maintainer
information is not invented by this release.

Public MCP server patch 0.1.0.dev3 makes optional training-policy display metadata
nonessential for public discovery. The inference engine remains 0.1.0.dev2; model
weights, transforms, default numerics and optional reproducibility mode are unchanged.
