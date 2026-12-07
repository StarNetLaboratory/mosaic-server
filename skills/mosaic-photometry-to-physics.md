---
name: mosaic-photometry-to-physics
description: Infer native redshift, SFH, SED or explicitly unresolved simulator quantities while documenting degeneracies and domain shift.
---
1. Describe the selected model. Check filter provenance, units and grids. Refuse
   implicit observational filter substitutions; there is no certified DEEP2 adapter.
2. For an illustrative optical/IR request use LSST g,r,i AB values [22.1,21.7,21.5]
   and WISE W1,W2 AB values [19.0,18.8]. Request redshift, sfh, SED and optionally
   stellar_mass. Stellar mass is explicitly `simulator_native`, not certified Msun.
3. If physical redshift is known, provide `redshift:{"value":0.3,"unit":"dimensionless"}`
   and remove redshift from targets. Observed/target overlap is rejected. Do not
   use unavailable target truth to set history validity. Every object needs an
   effective observation; unconditional inference is not exposed by this server.
4. Read files locally; keep SED/history arrays out of agent responses. SFH is in
   Msun/yr on cosmic age in Gyr. SED is observed f_nu Jy on rest Angstrom grid,
   with dimming already applied. Do not apply distance or redshift factors again.
   With observed redshift, future history bins are labeled as forecasts.
5. Report simulator-prior dependence, broadband degeneracy/non-identifiability,
   population-selection effects and synthetic-to-observational shift. No posterior
   errors or calibrated state probabilities exist. DEEP2 calibration/filter and
   meeting-version questions remain unresolved; the color discrepancy's physical
   cause is not established. Preserve negative/nonfinite diagnostic flags and all
   provenance. Do not claim arbitrary-subset accuracy or quantitative observational validation;
   public software/model availability does not establish either scientific claim.
