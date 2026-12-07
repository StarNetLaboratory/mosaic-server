MOSAIC is an internal, local CPU inference service for native simulator modalities.
Start with list_mosaic_models and list_mosaic_skills; load the matching recipe.
Describe the selected model and read its contract artifacts before assigning units.
Submit small structured objects/targets, or a provisioned JSON filename. Every
object must have at least one effective observed measurement. Missing inputs are
hidden queries; invalid histories are different. Select disjoint target bands.
Output labels create unique private directories; never supply arbitrary paths.
Read NPZ artifacts locally with allow_pickle=False, alongside metadata/provenance.
Report conditional simulator-prior predictions, numerical warnings and unresolved
simulator_native units. No posterior uncertainty or calibrated class probability.
No SDSS/CFHTLS/DEEP2 substitution, certified DEEP2 adapter, Vega conversion, clipping
or W3/W4 derivation. Arbitrary conditioning acceptance is not an accuracy guarantee.
Native DEEP2 calibration/filter provenance and meeting-figure versions remain
unresolved. Do not publish caller inputs or artifacts. No public endpoint, GPU or HPC dispatch is provided. Publication of the listed
inference assets is owner-authorized. This is a simulation-trained research preview;
quantitative observational inference is not validated. Transport is local stdio by default.
