"""Transport types only; scientific validation belongs to mosaic_inference."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictBool, StrictInt

ModelId = Literal[
    "skypatch100-v4-seed42-c2-50",
    "skypatch100-v4-seed42-bernoulli",
    "skypatch100-v4-seed43-c2-50",
    "skypatch100-v4-seed43-bernoulli",
]
ModalityId = Literal[
    "sfh",
    "mah",
    "mah_host",
    "core_state_history",
    "2MASS",
    "COSMOS",
    "F784",
    "LEGACYSURVEY",
    "LSST",
    "SPHEREx",
    "WISE",
    "M_ABS_SDSS",
    "M_ABS_WISE",
    "SED",
    "redshift",
    "peak_mass",
    "stellar_mass",
    "stellar_mass_zobs",
    "central",
    "merged",
    "core_state",
    "t25_a1",
    "t50_a1",
    "time_infall",
    "L_BOL_LSUN",
    "L_8_33UM_LSUN",
]
DEFAULT_MODEL = "skypatch100-v4-seed42-c2-50"


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class Observation(Record):
    unit: Annotated[str, Field(min_length=1, max_length=64)]
    values: Annotated[list[FiniteFloat], Field(min_length=1, max_length=11149)] | None = None
    value: FiniteFloat | None = None
    bands: Annotated[list[str], Field(min_length=1, max_length=102)] | None = None
    bin_indices: Annotated[list[StrictInt], Field(min_length=1, max_length=11149)] | None = None
    grid_id: Annotated[str, Field(max_length=64)] | None = None
    valid: Annotated[list[StrictBool], Field(min_length=1, max_length=11149)] | None = None


class Target(Record):
    modality: ModalityId
    bands: Annotated[list[str], Field(min_length=1, max_length=102)] | None = None
    bin_indices: Annotated[list[StrictInt], Field(min_length=1, max_length=11149)] | None = None


class Galaxy(Record):
    object_id: Annotated[str, Field(min_length=1, max_length=128)]
    observed: Annotated[dict[ModalityId, Observation], Field(max_length=26)]


class InferenceRequest(Record):
    objects: Annotated[list[Galaxy], Field(min_length=1, max_length=32)]
    targets: Annotated[list[ModalityId | Target], Field(min_length=1, max_length=26)]
