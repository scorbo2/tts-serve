"""422 responses that do not re-transmit the client's own payload.

Pydantic v2 puts the *offending input* in every validation error, and for the
error classes that are not attached to one small scalar field the input is the
**whole request body**: a missing field (``loc == ("body", "text")``), an extra
field, and any model (cross-field) validator failure (``loc == ("body",)``).  On
a TTS server the body routinely carries a multi-megabyte base64 voice clip, so
FastAPI's default 422 re-sent the user's reference recording back to whoever was
watching -- and into every error tracker, debug proxy and log shipper in between
(issue #78: 9,066,706 bytes in, 9,066,923 bytes out, for a typo next to the clip).

So the 422 keeps everything a client needs to *fix* its request -- ``loc``,
``msg``, ``type``, the bound in ``ctx`` -- and drops everything it already has:

* fields carrying a base64 payload (``audio_base64`` and any ``*_audio_base64``)
  are never echoed, only counted;
* any other oversized string is cut to a preview;
* a body dict is walked rather than dumped, so the audio inside it is redacted
  by the same rule (this is the case that produced the 9 MB response, and the
  one a name-only check misses -- the error is filed against ``text`` or
  against the model, not against the clip);
* ``inf``/``nan`` become their spelling, because Starlette serializes with
  ``allow_nan=False`` and a non-finite input used to turn the client's 422 into
  a server 500 (same failure mode as the response core's inf/nan sanitizer).

Deliberately *not* redacted: the error message and the field path.  A 422 that
says nothing is how a client ends up guessing at the schema instead of reading
``/capabilities``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

# Longest preview kept for an ordinary (non-payload) string input.  Long enough
# to spot 'Engligh' in a mistyped language code, short enough for a log line.
INPUT_PREVIEW_LIMIT = 200

# Field names that carry a base64 payload rather than a setting: 'audio_base64'
# itself and any '<qualifier>_audio_base64' (IndexTTS's 'emotion_audio_base64').
# Convention-based on purpose -- a server that later adds 'bgm_audio_base64' is
# covered without registering anything, while a scalar named 'audio_format' is
# not accidentally swallowed.
_BULK_FIELD = "audio_base64"

# Request models here are flat, so anything nested deeper than this belongs to a
# client that shoved a document into a field; summarising it loses nothing.
_MAX_DEPTH = 8

# Upper bound on how many individual errors one 422 lists.  Every unknown key
# gets its own error, so an over-eager client that POSTs its whole object graph
# would otherwise get an answer proportional to it -- the same "small request,
# enormous response" bug this module exists to fix, reached from the other side.
_MAX_ERRORS = 100


def is_bulk_field(name: str) -> bool:
    """Whether a request field carries a base64 payload that must never be echoed."""
    return name == _BULK_FIELD or name.endswith(f"_{_BULK_FIELD}")


def redact_value(
    value: Any,
    *,
    field: str = "",
    limit: int = INPUT_PREVIEW_LIMIT,
    _depth: int = 0,
) -> Any:
    """Summarise one submitted value so it is small, JSON-safe, and still recognisable.

    ``field`` is the name the value arrived under; it drives the bulk rule, and
    nested dict keys are matched against it as the walk descends.
    """
    if isinstance(value, str) and field and is_bulk_field(field):
        return _omitted_chars(value)

    if isinstance(value, str):
        return value if len(value) <= limit else f"{value[:limit]}… ({len(value)} chars)"

    # str() rather than the float: Starlette's JSONResponse forbids NaN/Infinity,
    # and a 422 that cannot be serialized is a 500 the client did not cause.
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)

    if isinstance(value, (bytes, bytearray)):
        return f"<{len(value)} bytes omitted>"

    if isinstance(value, Mapping):
        if _depth >= _MAX_DEPTH:
            return "<nested value omitted>"
        return {
            str(key): redact_value(item, field=str(key), limit=limit, _depth=_depth + 1)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set, frozenset)):
        if _depth >= _MAX_DEPTH:
            return "<nested value omitted>"
        return [redact_value(item, limit=limit, _depth=_depth + 1) for item in value]

    return value


def redact_validation_errors(
    errors: Iterable[Mapping[str, Any]],
    *,
    limit: int = INPUT_PREVIEW_LIMIT,
) -> list[dict[str, Any]]:
    """Redact the ``input``/``ctx`` of every pydantic error; keep its path and message.

    Copies each error rather than mutating it: the dicts belong to the exception,
    and a handler that rewrites them would corrupt the object a caller further
    up (or a test) still holds.
    """
    error_list = list(errors)
    redacted = [
        _redact_one(error, limit=limit) for error in error_list[:_MAX_ERRORS]
    ]
    omitted = len(error_list) - _MAX_ERRORS
    if omitted > 0:
        redacted.append(
            {
                "loc": [],
                "type": "too_many_errors",
                "msg": f"{omitted} further validation error(s) omitted from this response",
            }
        )
    return redacted


def _redact_one(error: Mapping[str, Any], *, limit: int) -> dict[str, Any]:
    """Redact a single error dict, leaving loc/msg/type (and everything else) intact."""
    redacted = dict(error)
    field = _field_of(error.get("loc"))
    if "input" in redacted:
        redacted["input"] = redact_value(redacted["input"], field=field, limit=limit)
    if "ctx" in redacted:
        # ctx holds bounds ('min_length', 'le', ...) and, for custom validators,
        # the exception itself.  No field name: the bounds are the actionable
        # part, so they pass through untouched unless they are absurd or unencodable.
        redacted["ctx"] = redact_value(redacted["ctx"], limit=limit)
    return redacted


def _field_of(loc: Any) -> str:
    """The field an error is filed against ('' for body-level / JSON-parse errors)."""
    if not loc:
        return ""
    return str(loc[-1])


def _omitted_chars(value: str) -> str:
    """The only thing a client is ever told about a submitted audio payload."""
    return f"<{len(value)} chars omitted>"


def validation_error_response(
    exc: RequestValidationError,
    *,
    limit: int = INPUT_PREVIEW_LIMIT,
) -> JSONResponse:
    """Build the 422 for a validation error: FastAPI's shape, with redacted inputs.

    ``jsonable_encoder`` is FastAPI's own default-handler step, kept so the
    document is byte-for-byte the shape clients already parse.
    """
    return JSONResponse(
        status_code=422,
        content={"detail": jsonable_encoder(redact_validation_errors(exc.errors(), limit=limit))},
    )


async def redact_validation_error(
    _request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """The exception handler every tts-serve server installs for ``RequestValidationError``.

    Module-level and argument-free on purpose: ``impl/tests/test_error_contract.py``
    asserts each server's registered handler *is* this function, which is only
    possible while there is exactly one of them.
    """
    return validation_error_response(exc)


def add_validation_error_handler(app: FastAPI) -> None:
    """Replace FastAPI's echoing 422 handler with :data:`redact_validation_error`."""
    app.add_exception_handler(RequestValidationError, redact_validation_error)
