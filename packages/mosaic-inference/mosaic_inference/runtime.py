"""Explicit CPU runtime policy; metadata imports stay Torch-free.

Launch with MOSAIC_CPU_REPRODUCIBILITY=1 and MKL_CBWR=AVX2 before importing Torch. Attention selection is
restored on exit; a package lock prevents overlap with other MOSAIC forwards.
"""
import os
import platform
import re
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

from .exceptions import RequestError

_LOCK = threading.RLock()
_PREPARED = False
_MKL_BRANCH = None
_CPU_VENDOR = None


def requested_mode():
    value = os.environ.get("MOSAIC_CPU_REPRODUCIBILITY", "0")
    if value not in {"0", "1"}:
        raise RequestError("MOSAIC_CPU_REPRODUCIBILITY must be 0 or 1")
    return "reproducible" if value == "1" else "default"


def configure_cpu_runtime():
    """Prepare the opt-in policy before Torch initialization; default is a no-op.

    This process-level recipe requests MKL AVX2 and verifies the actual Intel AVX2
    or validated AMD AUTO branch, two intra-op/24 inter-op threads and highest FP32
    matmul precision. It cannot be switched on after importing Torch.
    """
    global _PREPARED, _MKL_BRANCH, _CPU_VENDOR
    mode = requested_mode()
    if mode == "default":
        return mode
    with _LOCK:
        if not _PREPARED:
            if "torch" in sys.modules:
                raise RequestError("Reproducibility mode requires a fresh process: enable it before importing Torch")
            if os.environ.get("MKL_CBWR") != "AVX2" or not _mkl_at_launch():
                raise RequestError("Launch a fresh process with MKL_CBWR=AVX2 and MOSAIC_CPU_REPRODUCIBILITY=1; setting MKL inside Python is not supported")
            if os.environ.get("MOSAIC_TORCH_THREADS", "2") != "2":
                raise RequestError("Reproducibility mode qualifies MOSAIC_TORCH_THREADS=2 only")
            import torch

            if (platform.system() != "Linux" or platform.machine() != "x86_64"
                    or torch.__version__ != "2.6.0+cpu" or torch.version.cuda is not None
                    or not torch.backends.mkl.is_available()
                    or "2024.2" not in torch.__config__.show()
                    or torch.backends.cpu.get_cpu_capability() not in {"AVX2", "AVX512"}):
                raise RequestError("Reproducibility mode requires the qualified Linux x86_64 Torch 2.6.0+cpu / MKL 2024.2 stack")
            try:
                torch.set_num_threads(2)
                torch.set_num_interop_threads(24)
                torch.set_float32_matmul_precision("highest")
            except RuntimeError as error:
                raise RequestError("Cannot initialize reproducibility settings; start a fresh process") from error
            _CPU_VENDOR = _cpu_vendor()
            _MKL_BRANCH = _probe_mkl_branch()
            if not ((_CPU_VENDOR == "GenuineIntel" and _MKL_BRANCH == "AVX2")
                    or (_CPU_VENDOR == "AuthenticAMD" and _MKL_BRANCH == "AUTO")):
                raise RequestError("Actual MKL branch/CPU is outside the validated Intel AVX2 / AMD AUTO recipe")
            _PREPARED = True
        _verify()
    return mode


def _cpu_vendor():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("vendor_id"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    raise RequestError("Cannot verify the CPU vendor for the qualified recipe")


def _probe_mkl_branch():
    """Verify MKL's actual branch with one tiny BLAS call in an isolated child.

    The child avoids redirecting the MCP process's protocol stdout and never loads
    a model. Its interpreter/dependencies and process-start MKL setting match ours.
    """
    code = ("import torch; torch.set_num_threads(2); "
            "torch.mm(torch.ones(2, 2), torch.ones(2, 2))")
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "MKL_VERBOSE": "1"},
            capture_output=True, text=True, timeout=30, check=True,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise RequestError("Unable to verify the actual MKL branch; reproducibility mode is unavailable") from error
    branches = set(re.findall(r"CNR:([A-Z0-9_]+)", result.stdout + result.stderr))
    if len(branches) != 1:
        raise RequestError("MKL branch verification returned no unambiguous CNR record")
    return branches.pop()


def _mkl_at_launch():
    """Linux startup environment is independent of later os.environ mutations."""
    try:
        return b"MKL_CBWR=AVX2" in Path("/proc/self/environ").read_bytes().split(b"\0")
    except OSError:
        return False


def _verify():
    import torch

    if (not _PREPARED or not _mkl_at_launch() or os.environ.get("MKL_CBWR") != "AVX2"
            or os.environ.get("MOSAIC_TORCH_THREADS", "2") != "2"
            or torch.get_num_threads() != 2 or torch.get_num_interop_threads() != 24
            or torch.get_float32_matmul_precision() != "highest"
            or not torch.backends.mkldnn.enabled):
        raise RequestError("Effective runtime no longer honors reproducibility mode; restart with the qualified settings")


@contextmanager
def inference_runtime(mode, model):
    """Scope math SDPA to this forward, verifying FP32 and effective policy."""
    import torch

    with _LOCK:
        if requested_mode() != mode:
            raise RequestError("Runtime mode changed after model load; use a fresh process")
        if mode == "reproducible":
            _verify()
            if (model.config._attn_implementation != "sdpa" or model.training
                    or any(p.dtype != torch.float32 for p in model.parameters())
                    or torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda")):
                raise RequestError("Reproducibility mode requires eval FP32 SDPA inference without autocast")
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                if (not torch.backends.cuda.math_sdp_enabled()
                        or torch.backends.cuda.flash_sdp_enabled()
                        or torch.backends.cuda.mem_efficient_sdp_enabled()
                        or torch.backends.cuda.cudnn_sdp_enabled()):
                    raise RequestError("Cannot enforce math-only SDPA")
                yield effective_runtime(mode, model)
        else:
            yield effective_runtime(mode, model)


def effective_runtime(mode, model):
    import torch

    return {
        "mode": mode,
        "configuration_source": "MOSAIC_CPU_REPRODUCIBILITY",
        "mkl_cbwr": os.environ.get("MKL_CBWR"),
        "cpu_vendor": _CPU_VENDOR,
        "mkl_cnr_branch": _MKL_BRANCH if mode == "reproducible" else None,
        "mkl_branch_verification": "isolated_same-interpreter_BLAS_probe" if mode == "reproducible" else "not_requested",
        "strict_mkl_avx2_active": mode == "reproducible" and _MKL_BRANCH == "AVX2",
        "runtime_warnings": ["MKL_AVX2_CNR_UNAVAILABLE_VALIDATED_AMD_AUTO"]
            if mode == "reproducible" and _MKL_BRANCH == "AUTO" else [],
        "mkl_avx2_at_process_launch": _mkl_at_launch(),
        "mkl_available": torch.backends.mkl.is_available(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "intra_op_threads": torch.get_num_threads(),
        "inter_op_threads": torch.get_num_interop_threads(),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "parameter_dtype": str(next(model.parameters()).dtype),
        "attention_implementation": model.config._attn_implementation,
        "attention_policy": "math_only" if mode == "reproducible" else "default_dispatch",
        "sdpa_enabled": {"math": torch.backends.cuda.math_sdp_enabled(),
                         "flash": torch.backends.cuda.flash_sdp_enabled(),
                         "efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                         "cudnn": torch.backends.cuda.cudnn_sdp_enabled()},
        "torch_version": str(torch.__version__),
        "torch_git": torch.version.git_version,
        "torch_build": torch.__config__.show(),
        "qualification": "Three batch-one native requests on tested Intel/AMD CPU hosts; no universal or bitwise cross-platform guarantee",
    }
