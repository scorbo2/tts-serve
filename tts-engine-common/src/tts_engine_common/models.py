"""Pydantic models for the /capabilities document and the frozen response/health cores."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .core import RELEASE_VERSION, SCHEMA_VERSION


class ParamSpec(BaseModel):
    """Machine-readable metadata for a single request parameter.

    The ``type`` values mirror the JSON Schema types the Pydantic model emits
    for the supported field kinds, so a client app can drive input rendering
    (checkbox, number spinner, select, text) straight from this document.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    type: Literal["string", "integer", "number", "boolean", "array"]
    required: bool = Field(
        False,
        description=(
            "Whether the request must supply this field. Derived from the "
            "presence of a default in the Pydantic model, so it cannot drift."
        ),
    )
    default: Any = Field(None, description="Default value, when not required. null means 'no default'.")
    description: str = ""
    min: float | None = Field(None, description="Lower bound (number/integer only); see min_exclusive.")
    max: float | None = Field(None, description="Upper bound (number/integer only); see max_exclusive.")
    min_exclusive: bool = Field(
        False,
        description=(
            "Whether `min` excludes its own value (a Pydantic `gt=`, not `ge=`). "
            "A client must not offer `min` itself as a selectable value when "
            "this is true — the server rejects it."
        ),
    )
    max_exclusive: bool = Field(
        False,
        description="Whether `max` excludes its own value (a Pydantic `lt=`, not `le=`).",
    )
    step: float | None = Field(None, description="Suggested UI step for number inputs.")
    enum: list[str] | None = Field(None, description="Allowed string values (enum/Literal fields).")
    min_length: int | None = Field(None, description="Minimum string length.")
    max_length: int | None = Field(None, description="Maximum string length.")
    item_type: Literal["string", "integer", "number", "boolean"] | None = Field(
        None, description="Item type for 'array' parameters; null for all other types."
    )
    min_items: int | None = Field(None, description="Minimum number of items ('array' parameters only).")
    max_items: int | None = Field(None, description="Maximum number of items ('array' parameters only).")
    item_labels: list[str] | None = Field(
        None,
        description=(
            "Per-item display labels ('array' parameters only): one non-empty "
            "label per item, in order. Only valid for fixed-size arrays "
            "(min_items == max_items); null for variable-size arrays and all "
            "other types. Carried via the per-server override map — the JSON "
            "schema cannot express display labels."
        ),
    )
    group: Literal["common", "engine"] = Field(
        "engine",
        description="'common' fields come from the shared vocabulary; 'engine' fields are engine-specific.",
    )
    advanced: bool = Field(False, description="UI hint: tuck this parameter into an advanced section.")

    @model_validator(mode="after")
    def _check_exclusive_bounds(self) -> ParamSpec:
        """Reject an exclusivity flag on a bound that does not exist.

        ``min_exclusive`` means "the value of ``min`` is not acceptable", which
        says nothing without a ``min`` to exclude. The derivation only ever sets
        a flag alongside the bound it describes, so this guards the *override*
        path: a hand-written ``{"min_exclusive": true}`` must fail at import
        time rather than publish a bound that was never there.
        """
        unbound = [
            flag
            for flag, bound in (("min_exclusive", self.min), ("max_exclusive", self.max))
            if bound is None and getattr(self, flag)
        ]
        if unbound:
            raise ValueError(
                f"{', '.join(unbound)} for {self.name!r} describes a bound that "
                "is null — exclusivity is meaningless without the bound itself"
            )
        return self

    @model_validator(mode="after")
    def _check_item_labels(self) -> ParamSpec:
        """Enforce the item_labels contract (see the field description).

        With a variable item count, position N would name a different item on
        each request — a label that lies about what it labels. Enforced at the
        model level so both the derivation path and the override path fail at
        import time, not when a client renders the document.
        """
        if self.item_labels is None:
            return self
        # An unbounded array (both bounds None) is variable size too: without
        # the explicit None check, None == None would let it through as a
        # "fixed-size" array of size None, and the length check below would
        # then compare against None with a nonsense error message.
        if self.type != "array" or self.min_items is None or self.min_items != self.max_items:
            raise ValueError(
                f"item_labels for {self.name!r} requires a fixed-size array "
                "(type 'array' with min_items == max_items)"
            )
        if len(self.item_labels) != self.min_items:
            raise ValueError(
                f"item_labels for {self.name!r} has {len(self.item_labels)} "
                f"entries, but the parameter declares exactly {self.min_items} items"
            )
        if not all(label.strip() for label in self.item_labels):
            raise ValueError(f"item_labels for {self.name!r} must be non-empty strings")
        return self


class ReferenceAudioSpec(BaseModel):
    """What the engine wants to hear as the reference clip (None = no cloning)."""

    model_config = ConfigDict(extra="forbid")

    required: bool = Field(..., description="Whether a reference audio is mandatory for synthesis.")
    formats: list[str] = Field(default_factory=list, description="Accepted container/codec names (e.g. 'wav', 'mp3').")
    min_duration_s: float | None = Field(None, description="Recommended/required minimum clip duration in seconds.")
    max_duration_s: float | None = Field(None, description="Recommended/required maximum clip duration in seconds.")
    note: str = Field("", description="Human-readable guidance (truncation, quality, etc.).")


class Capabilities(BaseModel):
    """The GET /capabilities document for one engine server."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(SCHEMA_VERSION, description="Bump only on breaking document changes.")
    engine: str = Field(..., min_length=1, description="Stable engine slug, e.g. 'chatterbox'.")
    model: str = Field(..., min_length=1, description="Model identifier/checkpoint in use.")
    device: str = Field(..., min_length=1, description="Inference device, e.g. 'cuda', 'mps', 'cpu'.")
    sample_rate: int = Field(..., gt=0, description="Audio output sample rate in Hz.")
    watermarked: bool = Field(False, description="Whether output audio carries a watermark.")
    endpoint: str = Field("/synthesize", description="POST path for synthesis requests.")
    reference_audio: ReferenceAudioSpec | None = Field(None, description="Reference clip requirements, if the engine clones.")
    languages: list[str] | None = Field(
        None,
        description="Supported language codes, or null when the engine is language-agnostic / accepts free-form.",
    )
    parameters: list[ParamSpec] = Field(default_factory=list)


def _is_nonfinite(value: Any) -> bool:
    return isinstance(value, float) and (math.isinf(value) or math.isnan(value))


class CoreSynthesisResponse(BaseModel):
    """Frozen response core shared by every engine server.

    Engine servers subclass this to add extras (e.g. ``fid``, ``num_steps``);
    the core fields and their types never change without a schema_version bump.

    ``rtf`` and ``time_used`` are sanitized because engines can emit inf/nan on
    degenerate inputs and JSON cannot represent them (inf/nan -> null, nan -> 0.0).
    """

    audio_base64: str = Field(..., description="Generated WAV audio (PCM_16) as base64.")
    sample_rate: int = Field(..., gt=0, description="Audio sample rate in Hz.")
    seed: int = Field(..., description="Seed actually used for this generation.")
    time_used: float = Field(..., ge=0, description="Wall-clock generation time in seconds.")
    rtf: float | None = Field(
        ...,
        description="Real-time factor (time_used / audio duration); null when the audio duration is zero.",
    )

    @field_validator("rtf", mode="before")
    @classmethod
    def _sanitize_rtf(cls, value: Any) -> Any:
        return None if _is_nonfinite(value) else value

    @field_validator("time_used", mode="before")
    @classmethod
    def _sanitize_time_used(cls, value: Any) -> Any:
        return 0.0 if _is_nonfinite(value) else value


class CoreHealthResponse(BaseModel):
    """Frozen /health core shared by every engine server.

    Engine servers subclass this and override only ``serverType`` with their
    ``Literal`` label (the way engines subclass ``CoreSynthesisResponse`` and
    add extras).  Everything else is uniform by construction:

    * ``model`` / ``device`` stay plain ``str`` in the base because the
      per-server values are import-time constants (``MODEL_NAME_OR_PATH``,
      ``DEVICE``), not fixed literals.
    * ``version`` carries the single ``RELEASE_VERSION`` constant — the old
      per-server ``version="0.x.y"`` stamps that drifted between 0.1.0 and
      0.3.0 and matched no release anyone could name are gone; one bump in
      ``core.RELEASE_VERSION`` moves every server's /health at once.  It is
      deliberately *not* the ``schema_version`` advertised by /capabilities
      (see the version-bump skill for why those two numbers are independent).
    """

    status: Literal["ok"] = "ok"
    serverType: str = Field(
        ...,
        min_length=1,
        description="Engine label this server speaks, e.g. 'Chatterbox'. Override with a Literal.",
    )
    model: str = Field(..., description="Model identifier/checkpoint in use.")
    device: str = Field(..., description="Inference device, e.g. 'cuda', 'mps', 'cpu', 'mlx'.")
    version: str = Field(
        RELEASE_VERSION,
        description=(
            "tts-serve release version (see the README changelog).  Not to be "
            "confused with schema_version in GET /capabilities, which tracks "
            "the client contract and changes only on breaking changes."
        ),
    )
