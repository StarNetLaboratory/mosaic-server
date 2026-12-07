---
name: mosaic-tour
description: Discover the native MOSAIC contract and run a small illustrative local CPU inference with provenance.
---
1. Call `list_mosaic_models()` and `list_mosaic_skills()`. Confirm local availability
   and the object, batch, request-byte and artifact-byte limits. Default internal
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
   Licensing, scalar conventions and external clean-machine qualification remain
   release gates. This demonstration establishes software flow, not accuracy.
