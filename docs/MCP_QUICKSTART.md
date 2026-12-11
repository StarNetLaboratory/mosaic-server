# MCP quickstart

From the standalone source repository root, follow installation/README.md for
source installation or separately supplied approved wheels. That guide includes
pinned flagship download (real immutable revision and trusted manifest digest).
After the bundle is provisioned, create a new trusted operator registry:

```bash
python scripts/configure_registry.py /path/to/portable /path/to/models.json
export MOSAIC_REGISTRY_PATH=/path/to/models.json
export MCP_OUTPUT_ROOT=/path/to/private/artifacts
export MOSAIC_INPUT_ROOT=/path/to/provisioned/inputs
export CUDA_VISIBLE_DEVICES=''
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
/path/to/fresh-cpu-env/bin/python -m mcp_server --transport stdio
```

The public registry binds only skypatch100-v4-seed42-c2-50 to relative bundle locations and full
manifest hashes. Keep it operator-controlled and model assets immutable. It does
not authorize assets for publication. No arbitrary model path, checkpoint, URL or
remote Python code is accepted as a tool argument. A manifest downloaded alongside
untrusted weights does not establish trust by itself.

| Tool | Purpose |
|---|---|
| list_mosaic_models | Discover the configured flagship ID, availability and limits |
| describe_mosaic_model | Export contract and verified grids without loading Torch |
| compute_mosaic_predictions | Conditional CPU predictions to private local files |
| list_mosaic_skills | Discover scientific recipes |
| load_mosaic_skill | Read a selected scientific recipe |
| compute_mosaic_embeddings | Extract 768D frozen representations without an index |
| list_mosaic_retrieval_indices | Discover operator-configured local reference indices |
| describe_mosaic_retrieval_index | Verify index integrity and scientific property contracts |
| search_mosaic_similar_galaxies | Retrieve compatible local references and optional properties |

Four skills: mosaic-tour, mosaic-photometry-completion, mosaic-photometry-to-physics,
and mosaic-galaxy-retrieval.
They are also native MCP prompts. Use discovery, describe, load recipe, then compute.
Example structured compute arguments:

```json
{"model_id":"skypatch100-v4-seed42-c2-50","batch_size":1,"output_dir":"illustrative",
 "request":{"objects":[{"object_id":"illustrative","observed":{"LSST":{
 "bands":["g","r","i"],"values":[22.1,21.7,21.5],"unit":"mag_AB"}}}],
 "targets":["redshift","sfh","SED",{"modality":"LSST","bands":["u","z","y"]}]}}
```

Every object needs at least one effective observation. Observed and target selectors
must be disjoint. Return files are predictions.npz, metadata.json and provenance.json;
contract description separately exports model_contract.json and grids.npz. Access
paths on the server host. A local filesystem path is not a hosted download URL.
No raw SED/history arrays are put into tool responses. No public mode is supported.

The default registry utility includes only the flagship. `--include-internal` is
for internal research deployments and is not part of the initial public release.
The implementation still recognizes all four approved IDs; unprovisioned IDs are
rejected before loading. Empty registries and unknown IDs are rejected.

## Optional CPU reproducibility

Launch with `MOSAIC_CPU_REPRODUCIBILITY=1 MKL_CBWR=AVX2` before Torch initialization (restart Python or
the MCP server). Default behavior is unchanged. The mode requests MKL AVX2, verifies the actual vendor-specific branch, and uses FP32
and scoped math SDPA; unsupported settings fail explicitly. See CPU_REPRODUCIBILITY.md for the
tested envelope, effective provenance, three-request numerical evidence, latency
limits and preserved frozen-reference failures. The integrated interface has not
been executed on Phoenix.

On the tested AMD counterpart MKL uses AUTO; this is explicit in runtime provenance
and a separate runtime warning. Intel uses AVX2 CNR. This is the validated recipe,
not a claim that strict Intel CNR is available on AMD.

## Pin the public preview

Use the actual full revision in config/FLAGSHIP_PIN.json and
this trusted manifest digest: `6656e5dc6b9b66dfb948430815d64aa8fffea52bb593b61941d76a3eb6667706`.
Never replace an unknown revision with main. Example from the source repository root:

```bash
python scripts/download_pinned_bundle.py --repo StarNetLaboratory/MOSAIC-SkyPatch100-v4 --revision 4b58e148e3ac1c2518398c6f54f943b199d60009 --manifest-sha256 6656e5dc6b9b66dfb948430815d64aa8fffea52bb593b61941d76a3eb6667706 --output /path/to/portable/skypatch100-v4-seed42-c2-50
python scripts/configure_registry.py /path/to/portable /path/to/models.json
```

The public model URL is https://huggingface.co/StarNetLaboratory/MOSAIC-SkyPatch100-v4. See RESEARCH_PREVIEW.md for
the synthetic-to-observational domain gap and quantitative-use limitations.

## Official immutable model pin

Public model: https://huggingface.co/StarNetLaboratory/MOSAIC-SkyPatch100-v4

```bash
export MOSAIC_MODEL_REVISION=4b58e148e3ac1c2518398c6f54f943b199d60009
```

Trusted manifest SHA-256: `6656e5dc6b9b66dfb948430815d64aa8fffea52bb593b61941d76a3eb6667706`. The same values are recorded in
config/FLAGSHIP_PIN.json at the source repository root.

The historical MCP patch 0.1.0.dev3 made optional training-policy display metadata
nonessential for public discovery. Both packages are now 0.2.0.dev1. Model weights,
transforms, default reconstruction numerics and optional reproducibility mode remain unchanged.

For the operator-owned reference catalog workflow see [RETRIEVAL.md](RETRIEVAL.md).
Reconstruction and embedding extraction work without an index; search requires a
compatible index registered through MOSAIC_RETRIEVAL_REGISTRY.
