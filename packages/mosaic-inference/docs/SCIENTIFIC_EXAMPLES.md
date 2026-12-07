# Illustrative scientific examples

Run `python examples/scientific_examples.py /path/to/portable/MODEL /path/to/private/output`.
Choose --case photoz, completion, reconstruction, forward or heterogeneous.
Inputs are intentionally illustrative; no catalog rows are included. Examples are
conditional simulator-prior predictions and do not establish scientific accuracy.

Photo-z uses only LSST g/r/i. Completion targets disjoint u/z/y. Reconstruction
requests SFH/SED/redshift. Forward modeling uses a constructed smooth 101-bin MAH
in Msun/h on the exact bundle grid and observed redshift 0.3; it is not a measured
halo history. Heterogeneous batching uses optical and WISE examples with shared
targets and chunk size one. No target truth is used to set history validity.

No DEEP2 adapter, cross-survey relabeling, AB/Vega conversion or W3/W4 derivation.
Keep negative outputs/flags; no calibrated posterior or confidence intervals exist.
