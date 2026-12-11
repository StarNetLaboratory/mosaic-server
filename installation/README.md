# CPU installation from the standalone public source repository

Run commands from the repository root. The export includes installation/, scripts/,
packages/mosaic-inference and the MCP server source. It includes no model weights or
prebuilt wheels. Project-owner publication scope is authorized. Apache License 2.0 for MOSAIC software/weights and the public repository names
are confirmed. Contributor/citation and HEP-KE maintainer details are not invented.

Tested runtime: Linux x86_64, CPython 3.11, torch 2.6.0+cpu, Transformers 4.57.1,
NumPy 2.2.3, safetensors 0.5.3. No system-site-packages, modern environment, CUDA,
Accelerate, MPI or scheduler initialization is required. Other platforms are untested.

## Install the cloned/exported source

```bash
bash installation/install_cpu.sh --source /path/to/new-cpu-env
```

This creates a new venv, installs official CPU Torch and the tested pinned runtime
requirements, then builds/installs packages/mosaic-inference and the local server.
It does not look for wheels. For lightweight metadata-only source operation, use
`uv sync --locked` without the inference extra. `uv sync --locked --extra inference`
is the alternative full CPU source installation; uv.lock uses an explicit CPU index.

## Install approved wheels instead

Download the matching 0.2.0.dev1 mosaic_inference and mosaic_mcp_server wheels from
https://github.com/StarNetLaboratory/mosaic-server/releases/tag/research-preview-v0.2.0.dev1. Place exactly one wheel of each
package in a separate directory; verify their approved checksums before installing.
A cloned repository does not contain these wheels. Then run:

```bash
bash installation/install_cpu.sh --wheels /path/to/approved-wheels /path/to/new-cpu-env
```

This uses the same pinned dependencies and installs the supplied wheels with no
source build. Select one of the two explicit installation modes above. Both
modes validate local source/wheel inputs before creating an environment.

## Obtain and configure the approved flagship

The approved flagship is pinned below to its published immutable commit and trusted
manifest SHA-256, also recorded in config/FLAGSHIP_PIN.json:

```bash
/path/to/new-cpu-env/bin/python scripts/download_pinned_bundle.py --repo StarNetLaboratory/MOSAIC-SkyPatch100-v4 --revision 4b58e148e3ac1c2518398c6f54f943b199d60009 --manifest-sha256 6656e5dc6b9b66dfb948430815d64aa8fffea52bb593b61941d76a3eb6667706 --output /path/to/models/skypatch100-v4-seed42-c2-50
/path/to/new-cpu-env/bin/python scripts/configure_registry.py /path/to/models /path/to/models.json
```

The downloader pins every file to the supplied immutable revision, checks the trusted
manifest digest, requires the flagship model identity and verifies every asset hash.
It imports the bundled scripts/export_bundle.py; no release-preparation checkout is
required. Registry creation includes only the flagship by default. --include-internal
is for private research use; those checkpoints are not public release assets.
For an already provisioned approved bundle, scripts/export_bundle.py provides local
verified copy/hardlink export; it is not needed to download model weights manually.

## Start and connect a client

```bash
export MOSAIC_REGISTRY_PATH=/path/to/models.json
export MCP_OUTPUT_ROOT=/path/to/private/artifacts
export CUDA_VISIBLE_DEVICES=''
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
/path/to/new-cpu-env/bin/python -m mcp_server --transport stdio
```

Start offline inference after provisioning dependencies/models. MCP clients launch
that absolute interpreter with args ["-m", "mcp_server", "--transport", "stdio"] and
the registry/output environment variables. Codex IDE config.toml and scientific
request examples are in docs/CODEX_IDE.md and docs/QUICKSTART.md. These work with
source-installed and wheel-installed packages. Artifacts stay on the server host.

Independent earlier-release installation and actual stdio MCP inference have now
also succeeded on PACE Phoenix; the new opt-in interface is tested on NERSC only.
requirements-runtime.lock and requirements-cpu.lock preserve tested runtime pins;
uv.lock also checksums its resolution. Scientific inference is not rerun by the
focused source-export packaging checks. Official CPU wheel instructions:
https://pytorch.org/get-started/previous-versions/#v2-6-0

## Optional CPU reproducibility

Launch with `MOSAIC_CPU_REPRODUCIBILITY=1 MKL_CBWR=AVX2` before Torch initialization (restart Python or
the MCP server). Default behavior is unchanged. The mode requests MKL AVX2, verifies the actual vendor-specific branch, and uses FP32
and scoped math SDPA; unsupported settings fail explicitly. See ../docs/CPU_REPRODUCIBILITY.md for the
tested envelope, effective provenance, three-request numerical evidence, latency
limits and preserved frozen-reference failures. The integrated interface has not
been executed on Phoenix.

On the tested AMD counterpart MKL uses AUTO; this is explicit in runtime provenance
and a separate runtime warning. Intel uses AVX2 CNR. This is the validated recipe,
not a claim that strict Intel CNR is available on AMD.

The historical MCP patch 0.1.0.dev3 made optional training-policy display metadata
nonessential for public discovery. Both packages are now 0.2.0.dev1; model weights,
transforms, default reconstruction numerics and optional reproducibility mode are unchanged.

Retrieval software is included in both 0.2.0.dev1 packages. Configure an optional MOSAIC_RETRIEVAL_REGISTRY only after constructing your own local index; see ../docs/RETRIEVAL.md. Model assets remain pinned to the existing immutable revision.
