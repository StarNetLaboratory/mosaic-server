# MOSAIC — Multimodal Galaxy Inference

[![CI](https://github.com/StarNetLaboratory/mosaic-server/actions/workflows/ci.yml/badge.svg)](https://github.com/StarNetLaboratory/mosaic-server/actions/workflows/ci.yml)
`analysis` `cosmology` · Proposed for the [HEP-KE MCP server library](https://hep-ke.github.io/hep-servers/).

MOSAIC performs simulator-prior conditional reconstruction between native synthetic
galaxy observables and properties, including redshift, SFH, SED and missing bands.
Frozen 768-dimensional galaxy embeddings and exact cosine retrieval extend this interface.
The public flagship is [MOSAIC — SkyPatch100 v4](https://huggingface.co/StarNetLaboratory/MOSAIC-SkyPatch100-v4).
Only the flagship model is distributed. The independent source contains no weights,
trainer, generation pipeline, training dataset or private research history.

## At a glance

| Field | Value |
|---|---|
| Category/domain | analysis / cosmology |
| Scope | Simulation-trained research preview; quantitative observational inference unvalidated |
| Execution | Local CPU; Linux x86_64; qualified CPython 3.11 stack |
| HPC dispatch | No (`hpc=false`); no GPUs or scheduler initialization |
| Prefix/default port | mosaic / 8015 (generic local HTTP configuration; validated transport is stdio) |
| Hosted endpoint | None |
| CPU/memory | Default two intra-op threads; 16 GiB was allocated in completed validation, not a measured minimum |
| Model storage | 739,724,328-byte flagship weight plus metadata; allow space for dependencies/download caches |
| Versions | inference 0.2.0.dev1 / MCP server 0.2.0.dev1 |

Retrieval requires **your own compatible reference catalog**. No private catalogs,
precomputed embeddings or reference indices are distributed. Reconstruction and
embedding extraction remain functional with no index configured. See
[the executable retrieval workflow](docs/RETRIEVAL.md) and the independently
constructed [synthetic catalog example](examples/retrieval_demo.py).

## The science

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

## Tools

| Tool | Purpose |
|---|---|
| list_mosaic_models | Digest-bound local discovery and numerical/scientific qualification; no weight loading |
| describe_mosaic_model | Export native units, filters, grids, schema and limitations |
| compute_mosaic_predictions | Bounded local CPU conditional completion; files/provenance/flags, not calibrated uncertainty |
| list_mosaic_skills | Discover scientific workflow recipes |
| load_mosaic_skill | Read a chosen recipe before inference |
| compute_mosaic_embeddings | Extract frozen 768D mask-conditioned embeddings with the resident reconstruction model |
| list_mosaic_retrieval_indices | Discover operator-configured local references; empty when none are configured |
| describe_mosaic_retrieval_index | Verify reference integrity, conditioning, model/runtime provenance and property contracts |
| search_mosaic_similar_galaxies | Exact cosine Top-K with compatible masks, stable self exclusion and optional reference properties |

## Skills

| Skill | Purpose |
|---|---|
| mosaic-tour | Discover the contract and follow an illustrative inference flow |
| mosaic-photometry-completion | Complete disjoint native-model AB bands without filter substitution |
| mosaic-photometry-to-physics | Infer native redshift/SFH/SED while reporting degeneracy and domain limitations |
| mosaic-galaxy-retrieval | Extract representations and retrieve compatible local analogs with scientific qualifications |

## Install and run

Clone the [public source](https://github.com/StarNetLaboratory/mosaic-server).
From its root, install the Linux x86_64 / CPython 3.11 CPU stack into a fresh
virtual environment, download the pinned flagship bundle, and configure a registry:

```bash
bash installation/install_cpu.sh --source /absolute/path/to/new-venv
/absolute/path/to/new-venv/bin/python scripts/download_pinned_bundle.py \
  --repo StarNetLaboratory/MOSAIC-SkyPatch100-v4 \
  --revision 4b58e148e3ac1c2518398c6f54f943b199d60009 \
  --manifest-sha256 6656e5dc6b9b66dfb948430815d64aa8fffea52bb593b61941d76a3eb6667706 \
  --output /absolute/path/to/models/skypatch100-v4-seed42-c2-50
/absolute/path/to/new-venv/bin/python scripts/configure_registry.py \
  /absolute/path/to/models /absolute/path/to/models.json
```

The model revision and trusted manifest digest are also recorded in
config/FLAGSHIP_PIN.json. The registry exposes only the flagship; unprovisioned
identifiers are rejected. Do not substitute a mutable main revision.
See [installation/README.md](installation/README.md) for dependencies and the wheel
alternative. Source clones contain no wheels; use separately downloaded,
checksum-verified assets from the
[software release](https://github.com/StarNetLaboratory/mosaic-server/releases/tag/research-preview-v0.2.0.dev1).
No original research checkout, existing Conda environment or network access is
needed at runtime after provisioning. For direct Python inference see
[docs/PYTHON_QUICKSTART.md](docs/PYTHON_QUICKSTART.md).

## Connect a client

The repository's .mcp.json uses run_server.sh, which selects MCP_PYTHON or a local
.venv/.mcp-env and changes to the source root. Replace all absolute paths for your host:

```json
{
  "mcpServers": {
    "mosaic": {
      "command": "/absolute/path/to/mosaic-server/run_server.sh",
      "args": ["--transport", "stdio"],
      "env": {
        "MCP_PYTHON": "/absolute/path/to/new-venv/bin/python",
        "MOSAIC_REGISTRY_PATH": "/absolute/path/to/models.json",
        "MCP_OUTPUT_ROOT": "/absolute/path/to/private/artifacts",
        "MOSAIC_INPUT_ROOT": "/absolute/path/to/inputs",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1"
      }
    }
  }
}
```

The direct-Python option remains supported: use command
`/absolute/path/to/new-venv/bin/python`, args `["-m", "mcp_server", "--transport", "stdio"]`
and the same registry/input/output environment. For optional reproducibility, add
`MOSAIC_CPU_REPRODUCIBILITY=1` and `MKL_CBWR=AVX2` to the server environment before
Python starts; see the qualifications below. Discover models, describe the contract,
load a scientific skill, then compute. Outputs are local files on the server host.
See [docs/MCP_QUICKSTART.md](docs/MCP_QUICKSTART.md),
[docs/CODEX_IDE.md](docs/CODEX_IDE.md), and
[HEP-KE client connection instructions](https://hep-ke.github.io/hep-servers/#connect).
No hosted/public HTTP endpoint is provided.

## Development and tests

```bash
uv sync --locked --extra dev
uv run ruff check .
uv run pytest -m "not network and not slow"
uv run python tests/smoke_server.py
```

The standard CI runs these lightweight checks on Python 3.11 and 3.12. The dev
extra includes NumPy for independent synthetic index tests but omits optional Torch/Transformer inference dependencies.
Inference-dependent tests and inapplicable HPC/data contract cases report explicit skips in CI. Skipped
tests are not inference validation. To run the additional offline fixture tests:

```bash
uv sync --locked --extra dev --extra inference
uv run --extra dev --extra inference pytest -m "not network and not slow" -rs
```

Those tests use synthetic fixtures/mocked model loading, not full model inference.
The live stdio smoke test lists tools/prompts without loading weights. The committed
lock supports Linux x86_64; full scientific-stack qualification is CPython 3.11.
Lightweight Python 3.12 CI does not establish Python 3.12 numerical qualification.

The standard workflow also checks network-marked tests weekly and manually (currently
none are defined), builds wheel/sdist artifacts after passing tests, and publishes a
GitHub release only for a pushed `v*` tag. Branch/PR checks do not publish releases.
No weights are downloaded by these checks. Existing full-model verification and its
limits are summarized below; software CI does not validate observational accuracy.

## Limitations

The inference interface preserves default CPU dispatch and offers an optional mode:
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

Embeddings are mask-conditioned; arbitrary cross-modal alignment and a universal
mask-invariant representation are not guaranteed. Query/reference weights, units,
preprocessing, effective observed bins, pooling and provenance must be compatible.
Cosines are not probabilities or physical-equivalence guarantees; neighbor dispersion
is not calibrated uncertainty. Sparse photometry is degenerate, conventional
photometric retrieval can outperform learned embeddings, and novel-SFH-template
generalization is unproven. CPU/GPU differences can affect comparisons/rankings.

All domain, units, forecast, negative-output and warning limitations in The science
remain applicable. Default numerical behavior is preserved; no posterior calibration,
accuracy guarantee or original frozen-reference acceptance PASS is implied.

## Citation and license

For provisional citation, reference the
[software release research-preview-v0.2.0.dev1](https://github.com/StarNetLaboratory/mosaic-server/releases/tag/research-preview-v0.2.0.dev1)
(inference 0.2.0.dev1 / MCP server 0.2.0.dev1) and the
[immutable flagship model revision](https://huggingface.co/StarNetLaboratory/MOSAIC-SkyPatch100-v4/tree/4b58e148e3ac1c2518398c6f54f943b199d60009).
No paper, DOI or author list is assigned here.

MOSAIC-specific software and flagship weights use Apache License 2.0. Preserve
LICENSE, UPSTREAM_LICENSE, NOTICE and other original third-party notices.
Report software issues through
[GitHub Issues](https://github.com/StarNetLaboratory/mosaic-server/issues).
Proposed technical maintainer: Bin Xia ([@ai4xia](https://github.com/ai4xia));
initial technical maintainer role accepted.

Model repository naming and immutable asset versus documentation revisions are explained
in [docs/MODEL_IDENTITY.md](docs/MODEL_IDENTITY.md). The internal model identifier,
checkpoint SHA, and trusted inference manifest digest are unchanged by branding.
