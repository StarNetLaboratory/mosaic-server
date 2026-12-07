"""One resident backend per worker; independent of the generic MCP executor lock."""

import gc
import os
import threading
from contextlib import contextmanager

from .registry import Registry
from .settings import Settings

_LOCK = threading.RLock()
_MODEL = None
_KEY = None
_LOADS = 0


@contextmanager
def selected_model(settings, registry, model_id):
    global _MODEL, _KEY, _LOADS
    with _LOCK:
        registry.manifest(model_id)  # Check trusted identity even on a cache hit.
        key = (str(settings.registry), model_id, registry.entries[model_id]["manifest_sha256"],
               settings.threads, os.environ.get("MOSAIC_CPU_REPRODUCIBILITY", "0"))
        hit = _KEY == key
        if _KEY != key:
            _MODEL, _KEY = None, None
            gc.collect()
            from mosaic_inference import MosaicModel, configure_cpu_runtime

            configure_cpu_runtime()  # Must precede the first Torch import in this worker.
            import torch

            torch.set_num_threads(settings.threads)
            candidate = MosaicModel.from_bundle(registry.location(model_id), device="cpu")
            _MODEL, _KEY = candidate, key
            _LOADS += 1
        yield _MODEL, {"cache_hit": hit, "model_load_count": _LOADS}


def configuration():
    settings = Settings.environment()
    return settings, Registry(settings.registry)
