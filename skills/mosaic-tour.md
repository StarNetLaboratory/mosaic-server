---
name: mosaic-tour
description: Discover the native MOSAIC contract and run a small illustrative local CPU inference with provenance.
---
1. Call `list_mosaic_models()` and `list_mosaic_skills()`. Confirm local availability
   and the object, batch, request-byte and artifact-byte limits. Default public flagship
   model: `skypatch100-v4-seed42-c2-50`.
2. Call `describe_mosaic_model()` with output label `tour-contract`. Read
   `model_contract.json` and, when using histories/SED inputs, `grids.npz` locally.
3. Call `compute_mosaic_predictions` with this **illustrative synthetic** request:
   `{"objects":[{"object_id":"toy-1","observed":{"LSST":{"bands":["g","r","i"],"values":[22.1,21.7,21.5],"unit":"mag_AB"}}}],"targets":["redshift","sfh","SED"]}`.
   Pass it under the `request` argument and use output label `tour-predictions`.
4. Read returned paths. `predictions.npz` contains `object_ids`, `prediction__NAME`
   arrays and numerical flags; open with `numpy.load(..., allow_pickle=False)`.
   Scalars retain shape (N,1). Read `metadata.json` and `provenance.json`; retain
   model/normalization hashes and warning codes. Large arrays stay out of chat.
5. State that these are deterministic simulator-prior predictions, not calibrated
   posteriors. Native filters/units only; no observed survey conversion is implied.
   Negative values are preserved and flagged. Bins after observation are forecasts.
   Apache-2.0 for MOSAIC software/weights is confirmed. Scalar conventions remain
   limited as documented. Earlier CPU installs succeeded on NERSC and Phoenix;
   the integrated public interface is verified on NERSC only. This demonstration
   establishes software flow, not observational accuracy.

Public model: [MOSAIC — SkyPatch100 v4](https://huggingface.co/StarNetLaboratory/MOSAIC-SkyPatch100-v4).
The runtime model_id remains `skypatch100-v4-seed42-c2-50`; use the immutable
asset revision and manifest digest in config/FLAGSHIP_PIN.json.
