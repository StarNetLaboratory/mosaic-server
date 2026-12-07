# Model name, immutable assets and evolving documentation

Canonical public model: **[MOSAIC — SkyPatch100 v4](https://huggingface.co/StarNetLaboratory/MOSAIC-SkyPatch100-v4)**.
The repository was renamed server-side using Hugging Face's supported move mechanism;
no duplicate repository or weight upload was made. The former repository
`StarNetLaboratory/skypatch100-v4-seed42-c2-50` redirects to the canonical name.
The separate legacy `StarNetLaboratory/mosaic` repository is unchanged and is not this model.

| Identity | Value |
|---|---|
| Canonical repo_id | StarNetLaboratory/MOSAIC-SkyPatch100-v4 |
| Internal model_id | skypatch100-v4-seed42-c2-50 |
| Immutable inference asset revision | 4b58e148e3ac1c2518398c6f54f943b199d60009 |
| Trusted inference manifest SHA-256 | 6656e5dc6b9b66dfb948430815d64aa8fffea52bb593b61941d76a3eb6667706 |
| Weight SHA-256 | 1e5452e717458be7dc2382cb0319d1ca75400916ea1fb148c013752c7d5bc374 |
| Existing software release | research-preview-v0.1.0.dev3 |

The model's main branch has a newer Model Card documentation commit. It is **not** a
new checkpoint. All installation examples continue to pin the original complete asset
revision above; do not substitute main, the card commit or a mutable tag. Existing
software can resolve its old repository name through the redirect; canonical commands
supply the new name with the same original revision and trusted digest. No new package
release is needed for a documentation/repository-name update.

The bundle manifest hashes README.md and CITATION.cff as well as scientific assets.
At the newer documentation revision, only documentation entries in manifest.json and
SHA256SUMS are refreshed so that checksums remain internally consistent. Architecture,
weights, normalization, schema, bands, grids and transforms are byte-identical. The original
manifest and every original document remain available at the pinned asset revision.
The new documentation manifest has a different digest and is **not** the trusted inference
pin. This deliberately preserves strict verification: neither the downloader nor runtime
ignores, weakens or skips any original integrity check. A main-branch manifest must never
be combined with the original trusted digest or a mix of original/new documentation.

The Python API remains MosaicModel.from_bundle(...) and model.predict(...); the custom
numeric architecture does not support generic text AutoModel pipelines. Registry discovery
uses the internal identifier, not the Hugging Face display name. See the public Model Card
for the verified architecture, training-example/unique-identity distinctions, held-out
synthetic results and scientific limitations. Citation references remain the existing
software release plus the original immutable model revision; no manuscript authorship,
DOI or new scientific validation is implied by this branding update.
