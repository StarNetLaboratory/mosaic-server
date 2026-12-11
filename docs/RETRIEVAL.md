# Galaxy embeddings and local similarity retrieval

MOSAIC research preview 0.2.0.dev1 adds frozen-encoder 768-dimensional embeddings and exact FP32 cosine search. Reconstruction and embedding extraction require only the approved model bundle. Retrieval additionally requires an operator-configured local reference index. **No private simulation database, precomputed embeddings, galaxy IDs, or indices are distributed.**

## Install and connect

Use the source or wheel instructions in the repository README and installation/README.md. Both packages use version 0.2.0.dev1; keep the model pin in config/FLAGSHIP_PIN.json unchanged. Inference uses the immutable model revision `4b58e148e3ac1c2518398c6f54f943b199d60009`. Model weights are unchanged.

A single local stdio server exposes nine tools and four skills. Preserve the documented CPU environment and optional reproducibility settings. Example MCP client entry (replace the example absolute paths):

```json
{
  "mcpServers": {
    "mosaic": {
      "command": "/absolute/path/mosaic-server/run_server.sh",
      "args": ["--transport", "stdio"],
      "env": {
        "MCP_PYTHON": "/absolute/path/venv/bin/python",
        "MOSAIC_REGISTRY_PATH": "/absolute/path/models.json",
        "MCP_OUTPUT_ROOT": "/absolute/path/artifacts",
        "MOSAIC_RETRIEVAL_REGISTRY": "/absolute/path/indices.json",
        "CUDA_VISIBLE_DEVICES": "",
        "MOSAIC_TORCH_THREADS": "2"
      }
    }
  }
}
```

Omit MOSAIC_RETRIEVAL_REGISTRY until an index exists. Discovery then returns an empty catalog with instructions; search explains how to configure references. Reconstruction and embedding extraction remain independent of the index registry.

## Extract embeddings

```python
from mosaic_inference import MosaicModel
from mosaic_inference.retrieval import embed_galaxies

model = MosaicModel.from_bundle(".local/flagship")
objects = [{"object_id": "example-query", "observed": {
    "LSST": {"bands": ["g", "r", "i"], "values": [22.1, 21.7, 21.5], "unit": "mag_AB"}}}]
embedded = embed_galaxies(model, objects, batch_size=2)
assert embedded["embeddings"]["global_mean"].shape == (1, 768)
```

The same MosaicModel can call predict_batch for direct redshift/SFH/SED reconstruction. The MCP tools share the original resident model lifecycle; embedding forwards use its scoped runtime policy and do not reload weights or change global precision. Both global_mean (mean across all hidden tokens) and native_unified (equal average of modality-token means) retain the established numerical pooling operations. Choose one pool per index; query search uses that index's pool. The embedding tool's auto choice for its convenient embeddings array is global_mean; both pools are saved for compatible search. Other research pool variants are not exposed as public index choices.

MCP equivalent:

```python
# Arguments to compute_mosaic_embeddings:
{"objects": objects, "pooling": "auto"}
# Reuse the returned artifact_id in search_mosaic_similar_galaxies.
```

## Prepare a compatible reference catalog

Supply stable string IDs, native-unit observed records in the same format, and optional independently supplied reference properties. Each index requires one identical effective observed-modality/bin signature, compatible preprocessing, normalization, model weights and encoder implementation. Extra observations are not silently discarded. Build separate indices for g/r/i, full native LSST, native SFH, or other configurations. Missing/invalid measurements can change the effective signature; group references accordingly.

Do not invent unobserved physical truth. Associated properties are catalog annotations, not inferred from cosine scores. Give each property an explicit unit and definition and numeric values with same-shaped Boolean validity masks. Native model properties must retain the Model Card's qualifications, including unresolved simulator_native stellar masses and history forecast semantics. Independently provided properties may have different definitions; label them explicitly.

## Construct and register

```python
from mosaic_inference.retrieval import build_reference_index

spec = build_reference_index(".local/my-gri-index", embedded_references,
    pooling="global_mean", properties=properties,
    property_contract=property_contract)
# embedded_references comes from embed_galaxies(model, reference_objects).
# properties example: {"redshift": {"values": array_N_by_1, "valid": boolean_array_N_by_1}}
# property_contract example: {"redshift": {"unit": "dimensionless", "definition": "Catalog redshift"}}
```

Write an operator-owned indices.json (locations resolve relative to that file; absolute paths also work):

```json
{"indices": {"my-gri": {
  "path": ".local/my-gri-index",
  "manifest_sha256": "REPLACE_WITH_SPEC_MANIFEST_SHA256",
  "allow_cross_runtime": false
}}}
```

Set MOSAIC_RETRIEVAL_REGISTRY to its absolute path and reconnect the server. The registry digest binds index provenance. Array and property checksums are verified on load. Existing index directories are never overwritten. IDs, row ordering, weights, encoder, preprocessing, mask signature, pooling and runtime are checked for compatibility. Storage/working memory scale with N×768 and the supplied properties; optional property packs load in memory. Keep very large catalogs/history packs within local memory limits. This preview supplies a local builder, not distributed GPU orchestration or a public reference hosting service.

A complete, executable four-object example, generated from literal synthetic colors with arbitrary synthetic property labels:

```bash
.venv/bin/python examples/retrieval_demo.py --bundle .local/flagship \
  --index .local/toy-gri --registry .local/indices.json
export MOSAIC_RETRIEVAL_REGISTRY="$PWD/.local/indices.json"
```

These fixtures were constructed independently and contain no simulation-reference rows. They demonstrate software behavior, not physical accuracy. The toy catalog supports k<=4 (k<=3 if a known fixture self ID is excluded).

## Search and retrieve properties

After list_mosaic_retrieval_indices and describe_mosaic_retrieval_index:

```json
{
  "index_id": "synthetic-gri",
  "observed": {"LSST": {"bands": ["g", "r", "i"], "values": [22.1, 21.7, 21.5], "unit": "mag_AB"}},
  "query_id": "example-query",
  "k": 3,
  "property_fields": ["redshift"]
}
```

Pass those arguments to search_mosaic_similar_galaxies. Or supply embedding_artifact_id from compute_mosaic_embeddings, omitting observations. Known object IDs exclude their reference self row. Equal similarity scores use stable reference-row tie breaking. Specify an index ID if multiple registered indices share the same conditioning signature. The query count is bounded at 16, k at 100, and artifacts by the configured output-byte limit; lower k or request fewer fields for large histories.

Results contain private local artifact paths, integrity records, provenance, warnings and NPZ arrays: neighbor_ids, similarities, and requested reference__FIELD/reference_valid__FIELD. Read with allow_pickle=False. Request sfh/SED only when the reference catalog actually supplies them with valid units/grids. The user is responsible for reference-data distribution rights. No catalog is downloaded automatically.

Natural-language examples, **each requiring a compatible configured index with enough references**:

> Find galaxies with properties most similar to a galaxy with LSST AB magnitudes g=22.1, r=21.7, and i=21.5.

> Find the 20 galaxies with the most similar star formation histories to the supplied SFH.

> Compare MOSAIC's direct predictions with the physical properties of the retrieved galaxy analogs.

For the final example call compute_mosaic_predictions separately with disjoint targets, then compare its outputs to the native reference annotations. Preserve units, warnings, negative values and provenance. No reference truth for the query is implied.

## Scientific scope

Embeddings are mask-conditioned, not guaranteed universal or invariant to missing modalities. Arbitrary cross-modal alignment is not established. Cosine is not probability, physical equivalence, calibrated predictive uncertainty or a posterior. Neighbor dispersion cannot be interpreted as calibrated error bars. Sparse photometry is degenerate; conventional photometric retrieval may outperform the learned representation. SFH-template generalization is unproven.

MOSAIC is simulation-trained; synthetic-to-observational domain shift and arbitrary-catalog physical inference remain unresolved. Input definitions, units, transforms and index provenance must agree. CPU/GPU or numerical backend differences can affect embeddings/rankings. Cross-runtime search is rejected by default; an operator may explicitly set allow_cross_runtime=true, which adds a warning rather than a numerical guarantee. The optional public CPU reproducibility mode and its qualifications remain in CPU_REPRODUCIBILITY.md. None of these checks establishes observational accuracy.
