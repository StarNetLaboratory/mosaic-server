"""Shared helpers for every tool family in this server.

Conventions of the HEP-KE MCP server standard (kept minimal for the tutorial):
- every tool returns ArtifactResult (status, files, message, metadata) via ``ok(...)``
- arrays move between tools as CSV/NPZ/FITS FILE PATHS, never raw arrays
- tools that write files take ``output_dir``
- slow tools set ``fn.weight = "heavy"`` (serialized and heartbeated by the
  generic wrapper); the default weight is "light"

The full template version of this file (``_standard/template/tools/common.py``)
also has download/caching helpers (``fetch_file``, ``get_cached``) for servers
that pull public data; copy them in when you need them.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parents[1]
if not (REPO_ROOT / "pyproject.toml").is_file():
    # Installed-wheel resources live beside the unchanged generic wrapper.
    REPO_ROOT = REPO_ROOT / "mcp_server"


class ArtifactResult(BaseModel):
    """Uniform result contract returned by every tool."""

    status: Literal["success"]
    files: list[str]
    message: str
    metadata: dict[str, Any]


def ok(message: str, files: list | None = None, **metadata) -> ArtifactResult:
    """Build a successful ArtifactResult; extra keyword arguments become metadata."""
    return ArtifactResult(status="success", files=[str(f) for f in (files or [])],
                          message=message, metadata=metadata)


# ---------------------------------------------------------------- data kinds
# Used by data servers (those with tools/registry.py); harmless elsewhere.
DATA_KINDS: dict = {
    "catalog": "object-level data: catalogs, photometry, light curves, shear catalogs, maps",
    "summary_statistic": "measurements reduced from catalogs/maps, with covariance: correlation functions, "
                         "power spectra / bandpowers, BAO distances, Hubble diagrams, binned counts, n(z), "
                         "selection functions",
    "published_result": "published inference products: posterior chains, parameter constraints, best-fit "
                        "theory; for comparison only, never an analysis input",
    "meta": "discovery / skills",
}
COMPARISON_ONLY_NOTICE = ("Published inference product, for comparison only: compare it with your own analysis "
                          "of catalogs / summary statistics; do not feed it into fits as a measurement, and "
                          "label it as a published result in reports.")


def data_kind(kind):
    """Declare what kind of data a tool works on (put ABOVE @validate_call):
    "catalog", "summary_statistic", "published_result" or "meta".

    Sets ``fn.data_kind``; stamps ``metadata["data_kind"]`` on results, and
    published-result tools also get ``metadata["comparison_only"]``.
    """
    if kind not in DATA_KINDS:
        raise ValueError(f"data_kind must be one of {list(DATA_KINDS)}")

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            res = fn(*args, **kwargs)
            if isinstance(res, ArtifactResult):
                res.metadata.setdefault("data_kind", kind)
                if kind == "published_result":
                    res.metadata.setdefault("comparison_only", COMPARISON_ONLY_NOTICE)
            return res

        wrapper.data_kind = kind
        return wrapper
    return deco


# ---------------------------------------------------------------- outputs
def resolve_outdir(output_dir: str) -> Path:
    """Absolute output directory, created if needed."""
    outdir = Path(output_dir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir


def mpl():
    """Headless matplotlib pyplot (Agg), safe inside a server process."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save_fig(fig, outdir: Path, stem: str) -> Path:
    """Save ``fig`` as ``<outdir>/<stem>.png`` and close it."""
    path = outdir / f"{stem}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    mpl().close(fig)
    return path
