"""Thin MCP functions: validation, trusted lifecycle and private artifacts only."""

import json
import shutil
import time
from typing import Annotated

from pydantic import ConfigDict, Field, StrictBool, StrictInt, validate_call

from tools.common import ArtifactResult, ok

from .artifacts import label, output_directory, read_request
from .registry import LIMITATIONS
from .requests import DEFAULT_MODEL, InferenceRequest, ModelId
from .runtime import configuration, selected_model

VALIDATION = ConfigDict(extra="forbid", hide_input_in_errors=True)


@validate_call(config=VALIDATION)
def list_mosaic_models() -> ArtifactResult:
    """Use first to discover trusted local model IDs and internal scientific qualification; no weights are loaded."""
    settings, registry = configuration()
    return ok(
        "Locally provisioned approved model identifiers; inspect qualification before inference.",
        models=registry.list(),
        default_model=DEFAULT_MODEL,
        limits={
            "objects": settings.max_objects,
            "request_bytes": settings.max_request_bytes,
            "batch_size": settings.max_batch_size,
            "output_bytes": settings.max_output_bytes,
        },
    )


@validate_call(config=VALIDATION)
def describe_mosaic_model(
    model_id: Annotated[ModelId, Field(description="Approved identifier from list_mosaic_models.")] = DEFAULT_MODEL,
    output_dir: Annotated[
        str, Field(description="Simple output label, not an arbitrary filesystem path.")
    ] = "model-contract",
) -> ArtifactResult:
    """Use before constructing a request to inspect native units, bands and grids. Exports large metadata; never loads Torch or weights."""
    settings, registry = configuration()
    description = registry.describe(model_id)
    description["grids_file"] = "grids.npz"
    with output_directory(settings, output_dir) as directory:
        contract = directory / "model_contract.json"
        contract.write_text(json.dumps(description, indent=2, allow_nan=False))
        grids = directory / "grids.npz"
        shutil.copyfile(registry.location(model_id) / "grids.npz", grids)
    return ok(
        "Read model_contract.json and grids.npz before assigning units or selecting history/SED bins.",
        [contract, grids],
        model_id=model_id,
        modalities=26,
        limitations=LIMITATIONS,
        schema_version="mosaic-native-v1",
    )


def prepare_request(settings, registry, model_id, request, input_path, batch_size):
    if (request is None) == (input_path is None):
        raise ValueError("Provide exactly one structured request or input_path JSON filename")
    if input_path is not None:
        request = InferenceRequest.model_validate(read_request(settings, input_path))
    data = request.model_dump(mode="json", exclude_none=True)
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    if len(encoded) > settings.max_request_bytes:
        raise ValueError("Request exceeds configured byte limit")
    if len(data["objects"]) > settings.max_objects:
        raise ValueError("Object count exceeds configured interactive CPU limit")
    if not 1 <= batch_size <= settings.max_batch_size:
        raise ValueError("Batch size exceeds configured CPU limit")
    # Delegate all scientific validation/transforms; use effective source validity,
    # not a duplicate sentinel rule, to detect entirely unconditioned objects.
    from mosaic_inference.preprocessing import observed_normalize
    from mosaic_inference.schema import validate_records

    bundle = registry.validation_bundle(model_id)
    _, rows, selections = validate_records(bundle, data["objects"], data["targets"])
    for index, row in enumerate(rows):
        effective = 0
        for name, (_, values, valid) in row.items():
            _, actual_valid = observed_normalize(bundle, name, values, valid)
            effective += int(actual_valid.sum())
        if effective == 0:
            raise ValueError(
                f"Object at index {index} has no effective observations; unconditional inference is not exposed"
            )
    # Conservative allocation envelope (physical/logit/flags plus metadata).
    estimate = len(rows) * sum(len(i) for i in selections.values()) * 32 + 524288
    if estimate > settings.max_output_bytes:
        raise ValueError("Estimated output exceeds configured artifact limit; reduce objects or targets")
    return data, len(encoded)


@validate_call(config=VALIDATION)
def compute_mosaic_predictions(
    request: Annotated[
        InferenceRequest | None,
        Field(
            description="Small structured native-unit objects and explicit targets; illustrative examples are not survey adapters."
        ),
    ] = None,
    input_path: Annotated[
        str | None,
        Field(
            description="Alternatively, a direct-child JSON filename under the operator-configured input root; no URLs or arbitrary paths."
        ),
    ] = None,
    model_id: Annotated[
        ModelId, Field(description="Trusted approved model identifier; no checkpoint or bundle path is accepted.")
    ] = DEFAULT_MODEL,
    batch_size: Annotated[
        StrictInt,
        Field(ge=1, le=16, description="CPU chunk size, additionally bounded by the server limit (default maximum 2)."),
    ] = 1,
    return_normalized: Annotated[
        StrictBool, Field(description="Include normalized debugging arrays in NPZ, never inline in the response.")
    ] = False,
    output_dir: Annotated[
        str, Field(description="Simple label for a unique private request directory under the server output root.")
    ] = "predictions",
) -> ArtifactResult:
    """Use for conditional completion of missing native modalities/bands after inspecting the contract. Requires effective observations for every object; returns files and diagnostic warnings, never posterior uncertainty."""
    settings, registry = configuration()
    label(output_dir, settings.output_root)  # Reject invalid paths before loading weights.
    data, request_bytes = prepare_request(settings, registry, model_id, request, input_path, batch_size)
    started = time.perf_counter()
    with output_directory(settings, output_dir) as directory:
        with selected_model(settings, registry, model_id) as (model, lifecycle):
            result = model.predict_batch(
                data["objects"], data["targets"], batch_size=batch_size, return_normalized=return_normalized
            )
            result.provenance["mcp"] = {
                "trusted_manifest_sha256": registry.entries[model_id]["manifest_sha256"],
                "request_bytes": request_bytes,
                "batch_size": batch_size,
                **lifecycle,
            }
            result.save(directory)
        files = [directory / name for name in ["predictions.npz", "metadata.json", "provenance.json"]]
    return ok(
        "Conditional simulator-prior predictions saved. Inspect native units and numerical flags; no calibrated uncertainty is provided.",
        files,
        model_id=model_id,
        object_count=len(data["objects"]),
        targets=list(result.predictions),
        warning_codes=result.provenance["warnings"],
        runtime_mode=result.provenance["runtime"]["mode"],
        mkl_cnr_branch=result.provenance["runtime"]["mkl_cnr_branch"],
        runtime_warnings=result.provenance["runtime"]["runtime_warnings"],
        elapsed_seconds=time.perf_counter() - started,
        **lifecycle,
    )


compute_mosaic_predictions.weight = "heavy"
