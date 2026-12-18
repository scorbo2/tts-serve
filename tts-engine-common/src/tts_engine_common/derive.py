"""Derive the /capabilities document from a Pydantic request model.

The request model is the single source of truth (design decision D4): the
exact object that validates POST /synthesize produces the discovery document,
so the two can never drift. A small per-server override map layers on the UI
sugar the JSON schema cannot express (step, advanced, ...).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ValidationError

from .core import CORE_FIELDS
from .models import Capabilities, ParamSpec, ReferenceAudioSpec

# JSON Schema types we understand. Anything else is a loud error (R1: never
# silently emit a capabilities document that misdescribes validation).
_SCALAR_TYPES = ("string", "integer", "number", "boolean")
# 'array' is supported with flat scalar items only (see spec_from_schema);
# nested arrays and object items still raise DerivationError.
_SUPPORTED_TYPES = _SCALAR_TYPES + ("array",)

# Override keys that would lie about what the request model actually accepts.
_FORBIDDEN_OVERRIDE_KEYS = ("name", "type")


class DerivationError(ValueError):
    """A field's JSON schema cannot be mapped to a ParamSpec."""


def _pick_type_branch(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve the non-null branch of an anyOf/oneOf union.

    Pydantic v2 renders ``X | None`` as anyOf [X-schema, {type: null}]; we
    want the X-schema. Anything else (bare types, const, allOf) is passed
    through or rejected, respectively.
    """
    for key in ("anyOf", "oneOf"):
        branches = schema.get(key)
        if not branches:
            continue
        non_null = [b for b in branches if isinstance(b, dict) and b.get("type") != "null"]
        if len(non_null) != 1:
            raise DerivationError(f"Cannot derive a ParamSpec from ambiguous union: {schema!r}")
        return non_null[0]
    if "type" in schema:
        return schema
    raise DerivationError(f"Cannot derive a ParamSpec from unrecognized schema: {schema!r}")


def _numeric_bound(
    name: str, branch: dict[str, Any], inclusive_key: str, exclusive_key: str
) -> tuple[float | None, bool]:
    """Resolve one bound to ``(value, is_exclusive)``.

    Pydantic emits ``minimum``/``maximum`` for ``ge``/``le`` and
    ``exclusiveMinimum``/``exclusiveMaximum`` for ``gt``/``lt``, and never both
    for one field. Collapsing the two keys into a bare number (as this used to)
    made a ``gt=0.0`` field advertise ``min: 0.0``, so a client rendering a
    spinner from the document could offer the exact value the server rejects
    (issue #95). The flag is what keeps the document telling the truth.

    Both keys numeric at once is refused rather than resolved: no pydantic emits
    that (a draft-04 boolean ``exclusiveMinimum`` is not a number either), so it
    can only arrive from a hand-written or future schema — and answering it by
    preferring the inclusive key would silently republish the exact lie the flag
    exists to prevent.
    """
    found: list[tuple[str, float, bool]] = []
    for key, is_exclusive in ((inclusive_key, False), (exclusive_key, True)):
        value = branch.get(key)
        # bool is an int subclass in Python; JSON schema booleans are not numbers.
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            found.append((key, float(value), is_exclusive))
    if len(found) > 1:
        raise DerivationError(
            f"Field {name!r} carries both {found[0][0]} and {found[1][0]} as "
            "numeric bounds; expected one or the other. Refusing to guess which "
            "one makes the bound exclusive."
        )
    if not found:
        return None, False
    _, value, is_exclusive = found[0]
    return value, is_exclusive


def _enum_values(branch: dict[str, Any]) -> list[str] | None:
    """Enum values as strings (numeric literals are coerced for rendering)."""
    values = branch.get("enum")
    if values is None:
        return None
    return [v if isinstance(v, str) else str(v) for v in values]


def _array_item_type(name: str, branch: dict[str, Any]) -> str:
    """Validate and return the item type of an array branch.

    Only flat scalar item types are supported: a client rendering an array
    widget needs a single item type to render per-item inputs. Nested arrays
    and object items raise DerivationError (loud, at import time).
    """
    items = branch.get("items")
    if not isinstance(items, dict) or items.get("type") not in _SCALAR_TYPES:
        raise DerivationError(
            f"Unsupported JSON schema array items for field {name!r}: {items!r}; "
            "only flat scalar item types are supported."
        )
    return items["type"]


def spec_from_schema(name: str, schema: dict[str, Any]) -> ParamSpec:
    """Map one JSON Schema property to a ParamSpec.

    Raises DerivationError (a ValueError subclass) for shapes we do not
    support — deliberately loud rather than guessing.
    """
    branch = _pick_type_branch(schema)
    field_type = branch.get("type")
    if field_type not in _SUPPORTED_TYPES:
        raise DerivationError(f"Unsupported JSON schema type {field_type!r} for field {name!r}")

    # Pydantic emits an explicit "default" only when the field has one; a
    # missing key means the client must supply the field.
    has_default = "default" in schema

    item_type: str | None = None
    if field_type == "array":
        item_type = _array_item_type(name, branch)
        # minItems/maxItems are the array analogues of minLength/maxLength;
        # other bounds keys do not exist on array schemas.
        min_items = branch.get("minItems")
        max_items = branch.get("maxItems")
    else:
        min_items = None
        max_items = None

    min_value, min_exclusive = _numeric_bound(name, branch, "minimum", "exclusiveMinimum")
    max_value, max_exclusive = _numeric_bound(name, branch, "maximum", "exclusiveMaximum")

    return ParamSpec(
        name=name,
        type=field_type,  # type: ignore[arg-type]  # checked against _SUPPORTED_TYPES above
        required=not has_default,
        default=schema.get("default"),
        description=schema.get("description", ""),
        min=min_value,
        max=max_value,
        min_exclusive=min_exclusive,
        max_exclusive=max_exclusive,
        enum=_enum_values(branch),
        min_length=branch.get("minLength"),
        max_length=branch.get("maxLength"),
        item_type=item_type,  # type: ignore[arg-type]  # checked against _SCALAR_TYPES in _array_item_type
        min_items=min_items,
        max_items=max_items,
        group="common" if name in CORE_FIELDS else "engine",
    )


def _apply_overrides(spec: ParamSpec, name: str, overrides: dict[str, dict[str, Any]]) -> ParamSpec:
    """Merge the per-field override map onto a derived spec, validated.

    Invalid values raise ValueError so a misconfigured server fails at import
    time, not when the first client reads /capabilities.
    """
    override = overrides.get(name)
    if not override:
        return spec
    bad = sorted(set(override) & set(_FORBIDDEN_OVERRIDE_KEYS))
    if bad:
        raise ValueError(
            f"Overrides for field {name!r} may not set {bad}; that would "
            f"misdescribe the request model."
        )
    try:
        return ParamSpec(**{**spec.model_dump(), **override})
    except ValidationError as exc:
        raise ValueError(f"Invalid capabilities override for field {name!r}: {exc}") from exc


def build_capabilities(
    request_model: type[BaseModel],
    *,
    engine: str,
    model: str,
    device: str,
    sample_rate: int,
    watermarked: bool,
    endpoint: str = "/synthesize",
    reference_audio: ReferenceAudioSpec | dict[str, Any] | None = None,
    languages: list[str] | None = None,
    overrides: dict[str, dict[str, Any]] | None = None,
) -> Capabilities:
    """Project a Pydantic request schema into the capabilities document.

    Parameters
    ----------
    request_model:
        The same Pydantic model used to validate POST /synthesize.
    engine / model / device / sample_rate / watermarked / endpoint:
        Static per-server metadata the schema cannot express.
    reference_audio:
        Reference clip requirements (dict or ReferenceAudioSpec); None when the
        engine does not take a reference clip.
    languages:
        Supported language codes, or None when the engine is language-agnostic
        (client passes whatever the model understands).
    overrides:
        Optional ``{field_name: {param_spec_field: value}}`` map for UI sugar
        (step, advanced, group, ...). Keys must be request model fields;
        'name' and 'type' may not be overridden.

    Raises
    ------
    ValueError
        If an override references an unknown field, sets a forbidden key, or
        carries an invalid value.
    DerivationError
        If a field's JSON schema is not one of the supported shapes.
    """
    overrides = overrides or {}
    field_names = set(request_model.model_fields)
    unknown = sorted(set(overrides) - field_names)
    if unknown:
        raise ValueError(
            f"Capabilities overrides reference unknown request fields {unknown}; "
            f"known fields are {sorted(field_names)}"
        )

    properties = request_model.model_json_schema().get("properties", {})

    parameters: list[ParamSpec] = []
    for name in request_model.model_fields:  # preserve declaration order
        spec = spec_from_schema(name, properties[name])
        parameters.append(_apply_overrides(spec, name, overrides))

    if isinstance(reference_audio, dict):
        reference_audio = ReferenceAudioSpec(**reference_audio)

    return Capabilities(
        engine=engine,
        model=model,
        device=device,
        sample_rate=sample_rate,
        watermarked=watermarked,
        endpoint=endpoint,
        reference_audio=reference_audio,
        languages=languages,
        parameters=parameters,
    )
