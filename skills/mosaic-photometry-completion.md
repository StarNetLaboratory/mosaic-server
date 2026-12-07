---
name: mosaic-photometry-completion
description: Complete disjoint native-model photometric bands from named partial AB observations without filter substitution.
---
1. List models and describe the chosen model. Inspect exact named band order.
2. Use native LSST AB photometry only. For an illustrative test, submit
   `request={"objects":[{"object_id":"toy-completion","observed":{"LSST":{"bands":["g","r","i"],"values":[22.1,21.7,21.5],"unit":"mag_AB"}}}],"targets":[{"modality":"LSST","bands":["u","y"]}]}`
   to `compute_mosaic_predictions`, with output label `completion`.
3. Read `prediction__LSST` and `metadata.json`. Columns are in requested order
   u,y, not the model's internal order. Observed and target selectors must be
   disjoint; omitted bands remain hidden. No observations are interpreted as zero.
4. Retain model/preprocessing provenance and warning codes. No repeated imputation
   loop, clipping or uncertainty estimate is performed. AB/Vega and cross-survey
   filter conversions are unsupported. DEEP2 ugriz proxy, SDSS and CFHTLS data
   must not be relabeled LSST. Accuracy for this subset is not certified merely
   because the request is accepted. Keep scientific inputs and artifacts private.
