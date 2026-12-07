# Scientific metadata conventions

The checksum-bound public bundle schema is authoritative. The root CSV summarizes
fourteen previously reviewed fields; it contains convention summaries, not private
source implementations, raw HDF5 rows or an independent observational validation.
Private source aliases inside unchanged bundle metadata are provenance labels, not
files required for loading or inference.

Eight fields are certified from implementation plus original catalog metadata:

| Fields | Unit | Meaning |
|---|---|---|
| peak_mass | Msun/h | Maximum own-core infall_tree_node_mass over full stored history |
| t25_a1, t50_a1 | HACC_step | Nearest log(history+2) to log(fraction*peak+2), with late index clamp |
| time_infall | HACC_step | First core-state bin neither zero nor -1; no-infall fallback is final step |
| L_BOL_LSUN | Lsun | Integrated luminosity across entire actual stored wavelength grid |
| L_8_33UM_LSUN | Lsun | Integrated luminosity over rest 8-33 microns, not total infrared |
| M_ABS_SDSS, M_ABS_WISE | mag_AB | Rest-filter AB magnitude at 10 pc, retaining sightline IGM attenuation |

All eight are metadata-only changes. Numeric inputs remain in the original stored
convention and the forward/inverse transforms are unchanged. No mass h conversion,
time-to-Gyr conversion, K correction, luminosity rescaling or rounding was introduced.
The generic unit validator reads each staged schema, so old simulator_native labels
are rejected for these now-certified quantities. The original installed service keeps
its original schemas until the owner deliberately provisions the candidate registry.

Time edge cases matter: the formation helper replaces indices >=97 by index 96.
The infall helper returns index -1 if never noncentral, which selects final step 499;
it is not a null sentinel. Do not read these as scale factors or lookback times.
The steps_to_gyr utility used in simulation matching is not applied to stored scalars.
A future explicit conversion would need its own bidirectional validation.

The luminosity code's prose says the grid ends at 33 microns, but its actual L_BOL
integration uses the whole stored grid. The verified model grid extends to about
9951 microns. The release definition follows executable integration, not that stale
comment. L_8_33UM is an explicitly masked subrange. d_L is physical Mpc from an
interpolated FlatLambdaCDM(67.77,0.307115) table; z=0 uses the first positive distance.
Absolute AB uses fnu*(d_L/10pc)^2/(1+z), projected on the rest grid, with IGM retained.
No reconstruction of absent per-row generation versions or catalog joins is claimed.

stellar_mass and stellar_mass_zobs remain simulator_native: documentation says Msun and retained pools
use a=1, but the raw upstream UniverseMachine sm unit declaration was unavailable
locally. stellar_mass_zobs is an SFH integral but its surviving fraction uses raw UM sm;
it therefore inherits the unresolved upstream mass-unit assumption. Upstream haccytrees state derivation was also unavailable locally:
central, merged, core_state and core_state_history retain dimensionless regression
units and partial-evidence status for exact original state-generation provenance.
Documented codes are -1 unborn, 0 central, 1 satellite, 2 merged; observation states
are copied at the lightcone snapshot, histories use all 101 bins. Patch100 metadata
says merged cores are dropped. No calibrated probability interpretation is valid.

Other verified capabilities remain: SFH Msun/yr on cosmic-age Gyr; MAH Msun/h;
observed SED f_nu Jy on rest Angstrom grid; exact native apparent AB filters;
redshift dimensionless. Histories after observed epoch are forecasts. No observed
redshift means the server history/forecast boundary remains unknown. No clipping.
No certified DEEP2 adapter or implicit optical filter substitution is provided.

Current upstream source check: HACCyTrees revision 05593957ccf9a2206f2b7559204abf038cb53863,
coretree_reader.py:135-140, matches the documented state codes and precedence.
umachine_pyio revision ecd2ddc2b39dffd0d874a01a41fde2192f59c878, load_mock.py:43-81,
loads numeric memmaps directly without declaring sm units. These current sources
do not identify the original generation revision or original memmap unit convention.
See metadata/upstream_scientific_sources.json; no external code is vendored.
