"""Native MOSAIC inference. Metadata discovery does not import Torch."""

from .bundle import ModelBundle, list_local_models
from .exceptions import BundleError, RequestError
from .runtime import configure_cpu_runtime

__version__ = "0.1.0.dev2"
__all__ = [
    "configure_cpu_runtime",
    "MosaicModel",
    "PredictionBatch",
    "ModelBundle",
    "list_local_models",
    "BundleError",
    "RequestError",
]


def __getattr__(name):
    if name in {"MosaicModel", "PredictionBatch"}:
        from .predict import MosaicModel, PredictionBatch

        return {"MosaicModel": MosaicModel, "PredictionBatch": PredictionBatch}[name]
    raise AttributeError(name)
