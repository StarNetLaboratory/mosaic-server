import hashlib
import importlib.metadata
import json


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_hash(values):
    return hashlib.sha256(values.tobytes()).hexdigest()


def versions():
    return {
        name: importlib.metadata.version(name)
        for name in ("torch", "transformers", "numpy", "safetensors")
    }


def json_hash(value):
    def numeric(item):
        if hasattr(item, "tolist"):
            return item.tolist()
        raise TypeError(f"Unsupported request value: {type(item).__name__}")

    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, default=numeric).encode()
    ).hexdigest()
