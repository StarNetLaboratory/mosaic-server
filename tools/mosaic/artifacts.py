"""Private request directories; no arbitrary read or write paths."""

import json
import os
import re
import shutil
import uuid
from contextlib import contextmanager
from pathlib import Path


def label(output_dir, root):
    path = Path(output_dir)
    if path.is_absolute():
        if path.parent != root:
            raise ValueError("output_dir must be a simple label under the configured output root")
        text = path.name
    else:
        text = output_dir
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", text):
        raise ValueError("output_dir must be a label of 1..64 letters/digits/underscore/hyphen")
    return text


@contextmanager
def output_directory(settings, output_dir):
    prefix = label(output_dir, settings.output_root)
    settings.output_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    directory = settings.output_root / (prefix + "-" + uuid.uuid4().hex)
    directory.mkdir(mode=0o700)
    try:
        yield directory
        files = [p for p in directory.iterdir() if p.is_file()]
        if sum(p.stat().st_size for p in files) > settings.max_output_bytes:
            raise ValueError("Output artifact size limit exceeded; reduce objects or targets")
        for path in files:
            os.chmod(path, 0o600)
    except BaseException:
        shutil.rmtree(directory)
        raise


def read_request(settings, input_path):
    # Only an operator-provisioned, direct child JSON file; no path traversal or links.
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\.json", input_path):
        raise ValueError("input_path must be a JSON filename inside the configured input root")
    path = settings.input_root / input_path
    if path.is_symlink() or path.resolve().parent != settings.input_root:
        raise ValueError("Input symlinks and paths outside the input root are forbidden")
    with path.open("rb") as handle:
        data = handle.read(settings.max_request_bytes + 1)
    if len(data) > settings.max_request_bytes:
        raise ValueError("Request exceeds configured byte limit")
    return json.loads(data, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON number")))
