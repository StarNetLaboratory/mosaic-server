"""Server-controlled configuration; none of these paths are tool arguments."""

import os
from dataclasses import dataclass
from pathlib import Path


def bounded_env(name, default, lower, upper):
    value = int(os.environ.get(name, str(default)))
    if not lower <= value <= upper:
        raise ValueError(f"{name} must be in {lower}..{upper}")
    return value


@dataclass(frozen=True)
class Settings:
    registry: Path
    output_root: Path
    input_root: Path
    max_objects: int
    max_request_bytes: int
    max_batch_size: int
    max_output_bytes: int
    threads: int

    @classmethod
    def environment(cls):
        if os.environ.get("MCP_PUBLIC") or os.environ.get("MCP_ARTIFACT_URL"):
            raise ValueError("This internal server does not support public mode or artifact publishing")
        return cls(
            Path(os.environ.get("MOSAIC_REGISTRY_PATH", Path.home() / ".config/mosaic/models.json")).resolve(),
            Path(os.environ.get("MCP_OUTPUT_ROOT", Path.home() / ".local/share/mosaic/artifacts")).resolve(),
            Path(os.environ.get("MOSAIC_INPUT_ROOT", Path.home() / ".local/share/mosaic/inputs")).resolve(),
            bounded_env("MOSAIC_MAX_OBJECTS", 8, 1, 32),
            bounded_env("MOSAIC_MAX_REQUEST_BYTES", 524288, 1024, 2097152),
            bounded_env("MOSAIC_MAX_BATCH_SIZE", 2, 1, 16),
            bounded_env("MOSAIC_MAX_OUTPUT_BYTES", 8388608, 1024, 33554432),
            bounded_env("MOSAIC_TORCH_THREADS", 2, 1, 4),
        )
