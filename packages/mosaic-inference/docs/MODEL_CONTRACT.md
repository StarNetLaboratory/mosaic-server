# Native scientific contract

The authoritative contract is the checksum-validated `modality_schema.json` in each bundle. This version supports only the four final SkyPatch100 V4 scratch checkpoints with the same shapes and ordering. It explicitly retains `merged`; the later 25-field profile is incompatible. `manifest.json` pins the resolved completed checkpoint, F32 weights, effective architecture, preprocessing/metadata assets and research source hashes. Hashes identify artifacts; they do not establish their trust or redistribution license.

| Ordered vector group | Physical width |
|---|---:|
| sfh | 117 |
| mah | 101 |
| mah_host | 101 |
| core_state_history | 101 |
| 2MASS | 3 |
| COSMOS | 31 |
| F784 | 2 |
| LEGACYSURVEY | 8 |
| LSST | 6 |
| SPHEREx | 102 |
| WISE | 7 |
| M_ABS_SDSS | 5 |
| M_ABS_WISE | 4 |
| SED | 11149 |

Packed scalar order: `redshift, peak_mass, stellar_mass, stellar_mass_zobs, central, merged, core_state, t25_a1, t50_a1, time_infall, L_BOL_LSUN, L_8_33UM_LSUN`. Each scalar has one token. The encoder always sees 712 tokens. SED embeds 112 patches of 100 values; 51 trailing structural bins are zero-padded internally and removed from returned scientific arrays. RoPE positions, local/global attention settings, numeric mask value and heads remain those of the source implementation.

The safetensors header has 184,924,914 stored F32 parameters. The architecture has 18 layers, width 768, 12 heads, FFN 3072, SDPA, global attention every third layer, local window 128 and RoPE theta 160000/10000. The constructor passes the original effective defaults rather than interpreting the legacy names `attention_probs_dropout_prob` and `hidden_dropout_prob` as new ModernBERT settings. In particular saved `attention_dropout=0.0`, `embedding_dropout=0.0`, `mlp_dropout=0.0`; the separate modality embedding dropout is 0.1 and disabled in eval. The loader compares effective configuration with the saved architecture, checks finite F32 tensors and loads strictly. A CPU float32 model remains resident for repeated calls; there is no global model cache.

| Quantity | Accepted unit / convention |
|---|---|
| Native apparent survey photometry | `mag_AB`, exact named model filters |
| SFH | `Msun/yr`, frozen cosmic-age grid in Gyr |
| MAH / host MAH | `Msun/h`, frozen cosmic-age grid in Gyr |
| Redshift | `dimensionless`, observation redshift |
| SED | `Jy`, observed f_nu on rest-wavelength grid in Angstrom; dimming already applied |
| State fields | `dimensionless`, continuous simulator-code regressions |
| stellar_mass | `simulator_native`, upstream raw sm unit certification unresolved |

Unit evidence: SuperMockLoad `loader.py` documents AB magnitudes, SFR and halo-mass axes; `plots.py` documents Angstrom SED projection. SED assembly attributes specify `fnu_jy_obs_on_restgrid`, `sed_units=Jy`, and `lambda_obs=wave_rest*(1+z)`. Exported effective wavelengths are microns. Time grids supply `sfh_age_gyr`, `sfh_redshift` (117) and `mah_age_gyr`, `mah_redshift`, `mah_step` (101). All 17 accessible SkyPatch100 SED assembly/shard files have identical shared wavelength arrays. This does not establish cross-patch identity for other absent datasets. The package returns grid identities with each field, plus selected coordinates with predictions. The full shared arrays remain available as `model.bundle.grids`.

Named photometry follows `band_names.json`, removing only the exact modality prefix. LSST is `[z,g,r,y,u,i]`; 2MASS `[Ks,J,H]`; WISE `[W1,W2,z_DEcam,y_DEcam,r_DEcam,g_DEcam,i_DEcam]`. COSMOS casing and mixed filter names are retained. SPHEREx's nontrivial order is never numerically sorted. Absolute-magnitude heads are separate from apparent survey heads; absolute WISE W3/W4 tokens are not derived apparent W3/W4 photometry. No survey substitution, Vega conversion or filter harmonization is performed.

Forward preprocessing duplicates `ScalingMultiIODataset._transform`: float32 input measurements; V4 history helper; float32 mean/std; `(transformed-mean)/std`; `nan_to_num(..., nan=0, posinf=0, neginf=0)`; final float32 cast. Visible nonfinite measurements are rejected before execution. V4 MAH filling internally uses float64, as the source does. Other log fields use float32 `log10(max(x,0)+epsilon)` (public physical inputs reject negative ordinary mass/luminosity/SED values); epsilon is `1e-8`, except SED `1e-30`. SFH uses `log1p(SFR/0.001)` directly without positive clipping. Values at or below -0.001 are outside its mathematical domain and rejected.

MAH fills only its leading zero sentinel prefix; later zeros stay physical zeros. Host MAH fills its leading -1 prefix and forward-fills remaining -1 gaps. Entirely sentinel observed histories bypass the transform, yielding normalized zero and false validity. Inverse sentinel restoration is impossible: it is not claimed. Final output first reverses z-score, then applies `0.001*expm1` to SFH, `expm1` to halo histories and `10**x-epsilon` to ordinary log fields. No negative-value clipping, monotonicity repair, probability conversion or physical-constraint projection is applied.

`labels=True` means hidden query. `valid=False` means physically invalid and excludes that token from attention keys, while fixed sequence positions remain. Ordinary missing modalities remain valid hidden queries. The public request accepts validity only with supplied halo histories; hidden target-derived validity is never accepted. The frozen research cache contains truth-derived history validity, so low-level cache parity is explicitly separate from public-request validation. Changing hidden placeholders cannot change outputs. Target selection is applied after the complete forward pass.

For training documentation only: `_mask_vector` with 0<p<1 chooses whole-modality masking with probability 0.5 during training; otherwise it draws random spans with nominal budget `ceil(p*width)`. Spans may overlap, so unique masked count can be below that budget. It is not independent Bernoulli per bin, and p=0.2 is not the whole-modality masking probability. SED span units are patches. Scalars draw independent p=0.5 masks. C2-50 chooses the structured observation branch with probability 0.5 and this random branch otherwise. Deterministic inference applies none of these random masking operations.

Numerical checks flag nonfinite values and negative predictions for positive quantities; MAH outputs additionally flag decreases along chronologically ordered selected bins while preserving requested output order. These flags are diagnostics, not calibrated validity or confidence. With known physical redshift, histories identify bins whose grid redshift lies below observation redshift as future bins; they are forecasts. Continuous state regressions need independent interpretation and are not probabilities. Strongly negative/out-of-range outputs are preserved with flags. No calibrated training-support bounds are invented.

Public-release blockers remain: licensing, exact scalar definitions, broader accuracy validation, unresolved observed DEEP2 filter/calibration provenance, population selection and restricted conditional synthetic color support. The +0.456 u−g and −0.390 g−r audit discrepancies remain scientifically unresolved; no physical cause is assigned. No observed catalog is used as a numerical golden here.


Release-candidate certification updates: see SCIENTIFIC_METADATA.md and root CSV; these supersede the earlier unresolved labels for eight fields.

Independent earlier-release installation and actual stdio MCP inference completed
on PACE Phoenix. See CPU_REPRODUCIBILITY.md for matched-runtime qualification and
the preserved frozen-reference acceptance failure; new interface execution is NERSC-only.
