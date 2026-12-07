# Optional CPU reproducibility mode

Default dispatch is unchanged. Launch with `MOSAIC_CPU_REPRODUCIBILITY=1 MKL_CBWR=AVX2` before importing
Torch or loading a model. A fresh process is required for activation. Both the
standalone package and MCP server read this same operator environment variable;
it is not a per-request MCP argument. Explicit `0` (or unset) selects default mode.

```bash
MOSAIC_CPU_REPRODUCIBILITY=1 MKL_CBWR=AVX2 python your_inference.py
MOSAIC_CPU_REPRODUCIBILITY=1 MKL_CBWR=AVX2 python -m mcp_server --transport stdio
```

For an MCP client, add `"MOSAIC_CPU_REPRODUCIBILITY": "1"` and `"MKL_CBWR": "AVX2"` to the server's `env`
map alongside its registry/output settings, then restart the server. No change to
the current working Codex connection is required or performed by this release.

```python
# Launch this script with both environment variables set (see shell command above).
from mosaic_inference import MosaicModel
model = MosaicModel.from_bundle('/approved/portable/flagship')
# predict/predict_batch use the selected policy; inspect result.provenance['runtime'].
```

The policy verifies `MKL_CBWR=AVX2` in the Linux process-start environment before
importing Torch. Setting MKL_CBWR only inside Python is rejected: integration logs
showed CNR:AUTO on AMD; the same behavior is present in the validated saved runs.
This reflects Intel's documented non-Intel fallback, not proof of late-setting failure.
It fixes two intra-op and
24 inter-op threads and highest FP32 matmul precision, and restricts SDPA to MATH
within inference. An existing conflicting MKL_CBWR value, late Torch initialization,
unsupported stack/CPU, changed thread/precision settings, non-FP32 weights, training
mode, autocast or a non-SDPA model raises an explicit error. It never silently falls
back. Invalid switch values are rejected at model loading. Discovery remains
metadata-only and does not claim that a runtime has been initialized.

The qualified stack is Linux x86_64, CPython 3.11, Torch 2.6.0+cpu (commit
2236df1770800ffea5697b11b0bb0d910b2e59e1), oneMKL 2024.2 build 20240605,
oneDNN 3.5.3, Transformers 4.57.1, NumPy 2.2.3 and safetensors 0.5.3. Tested hosts
are NERSC AMD EPYC (AVX2) and PACE Phoenix Intel Xeon Gold 6226 (AVX512).
Runtime provenance records the effective policy, MKL environment, threads, precision,
SDPA flags, CPU capability, Torch version/commit/build and parameter dtype.

The math-attention context restores prior backend flags even on exceptions. A
package lock prevents overlapping MOSAIC forwards from observing another MOSAIC
call's temporary policy. PyTorch backend controls are process settings: unrelated
concurrent Torch workloads should run in a separate process. MKL/thread settings
are intentional process-level opt-in settings, not temporary per-request switches.
The tested envelope is batch size one; larger batches have no cross-platform guarantee.

Independent clean CPU installations, direct Python and actual stdio MCP inference
succeeded on NERSC and PACE Phoenix for the earlier release. The diagnostic runtime
combination passed all physical and normalized outputs for three illustrative
requests: g/r/i demonstration, g/r only (hide i), and g/r/i fainter by 0.5 mag.
There were zero violations in 67,620 compared output elements at atol=1e-6,
rtol=1e-5, with matching flags/warnings and exact local repeats for the two variants.
This new public configuration interface is integrated and tested on NERSC only;
its Phoenix qualification derives from the prior diagnostic configuration, not
execution of the newly integrated interface on Phoenix.

Existing NERSC single-request timings changed by -5.61% to +2.35%. Small sample
counts and startup effects (including a retained 33.475609 s Phoenix outlier)
prevent a reliable steady-state overhead estimate. No performance promise is made.

Historical default-runtime references and matched-runtime references are separate
contracts. Under this mode the canonical NERSC/Phoenix pair passes each other, but
normalized SFH still fails the original frozen reference in nine NERSC and six
Phoenix bins. Original Phoenix default acceptance failed seven physical/twelve
normalized SFH bins. These failures remain failures; no reference, tolerance, model,
transform or scientific warning is repaired or replaced. Agreement is not bitwise
across hosts, a universal cross-platform guarantee, or a scientific accuracy benchmark.
Simulation priors, uncalibrated uncertainty, arbitrary-subset accuracy warnings and
negative SFH flags remain in force. The default mode is preserved.

## Actual MKL branch and transparent AMD handling

The mode implements the experimentally validated environment recipe, not strict
Intel CNR on every CPU. The saved NERSC AMD logs report CNR:AUTO even with
MKL_CBWR=AVX2; saved Phoenix Intel logs report CNR:AVX2. The earlier report's broad
statement about AVX2 logs applies to Intel, not AMD. Original arrays and reports
remain preserved, with this interpretation correction alongside them.

At activation, a tiny isolated same-interpreter BLAS subprocess verifies the actual
MKL CNR record without touching the MCP worker's protocol stdout or loading a model.
The mode accepts Intel/AVX2 or the validated AMD/AUTO pairing; unexpected branches,
unknown CPUs, ambiguous/missing probe output or probe failures raise an error.
Provenance records mkl_cnr_branch, cpu_vendor, branch verification method and
strict_mkl_avx2_active. AMD sets strict_mkl_avx2_active=false and includes
MKL_AVX2_CNR_UNAVAILABLE_VALIDATED_AMD_AUTO in runtime_warnings. The MCP result
also exposes these runtime warnings. Scientific warning codes remain unchanged.
The one-time verification process adds startup work; no new timing guarantee is
claimed. Changing this recipe into universal strict Intel AVX2 CNR would contradict
the observed AMD runtime. No alternate numerical kernel or workaround is introduced.

[Intel oneMKL CNR documentation](https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-linux/2025-1/get-started-with-conditional-num-reproducibility.html)
describes the non-Intel AUTO fallback. The public summary above records the saved-log interpretation; internal diagnostic
records are not required or distributed for inference.
