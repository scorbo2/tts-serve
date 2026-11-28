"""Tests for the shared 422 redaction (``tts_engine_common.errors``).

Two layers, because the bug had two layers: the pure redactor (what gets
summarised), and the HTTP surface (what actually leaves the server).  The
issue-#78 shape -- a multi-megabyte clip riding inside the ``input`` of a
*different* field's error -- is asserted end-to-end, since a name-only redactor
passes every unit test and still ships the recording.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tts_engine_common import (
    INPUT_PREVIEW_LIMIT,
    add_validation_error_handler,
    is_bulk_field,
    redact_validation_error,
    redact_validation_errors,
    redact_value,
)
from tts_engine_common.errors import _MAX_ERRORS

# Stands in for a reference clip: long enough that an accidental echo is obvious
# in an assertion, short enough to keep the test suite brisk.  It must stay
# *within* CLIP_MAX_LENGTH below, so tests about some other field's error are not
# hijacked by an audio-bound error the redactor never had to handle.
BULK = "A" * 1200

# The miniature stand-in for the servers' MAX_AUDIO_B64_LEN = 10_000_000.
CLIP_MAX_LENGTH = 10_000


# ---------------------------------------------------------------------------
# The bulk-field rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("audio_base64", True),
        ("emotion_audio_base64", True),  # IndexTTS's second clip
        ("bgm_audio_base64", True),  # a field nobody has written yet
        ("audio_format", False),  # a scalar setting, not a payload
        ("reference_text", False),
        ("audio_base64_length", False),
        ("", False),
    ],
)
def test_isBulkField_followsAudioBase64Convention(name: str, expected: bool) -> None:
    # GIVEN a request field name / WHEN classified / THEN only base64 payloads match:
    assert is_bulk_field(name) is expected


# ---------------------------------------------------------------------------
# redact_value: one submitted value in, one small JSON-safe value out
# ---------------------------------------------------------------------------


def test_redactValue_withBulkFieldValue_replacesItWithCount() -> None:
    # GIVEN a clip submitted under a bulk field name:
    # WHEN redacted / THEN only its size survives -- even a small clip is never echoed:
    assert redact_value(BULK, field="audio_base64") == f"<{len(BULK)} chars omitted>"
    assert redact_value("short", field="emotion_audio_base64") == "<5 chars omitted>"


def test_redactValue_withOrdinaryFieldAtOrBelowLimit_keepsValueVerbatim() -> None:
    # GIVEN small scalar-ish inputs on ordinary fields:
    # THEN they survive untouched, so the 422 stays actionable:
    assert redact_value("Engligh", field="language", limit=200) == "Engligh"
    assert redact_value("x" * INPUT_PREVIEW_LIMIT, field="text") == "x" * INPUT_PREVIEW_LIMIT
    assert redact_value(7, field="seed") == 7
    assert redact_value(True, field="denoise") is True
    assert redact_value(None, field="reference_text") is None


def test_redactValue_withOversizedOrdinaryString_keepsPreviewAndTotal() -> None:
    # GIVEN a long string that is not a known payload field (a client that POSTed
    # a transcript the size of a novel):
    value = "the quick brown fox " * 100

    # WHEN it is redacted:
    redacted = redact_value(value, field="reference_text", limit=50)

    # THEN the head is kept for recognition and the true size is still reported:
    assert redacted.startswith(value[:50])
    assert redacted.endswith(f"… ({len(value)} chars)")
    assert len(redacted) < 100


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_redactValue_withNonFiniteFloat_stringifiesIt(value: float) -> None:
    # GIVEN a non-finite float (only reachable from a permissive JSON parser --
    # Python's own json module happily emits "Infinity"):
    # THEN it becomes its spelling, because Starlette serializes with
    # allow_nan=False and an unserializable 422 shows up as a 500:
    redacted = redact_value(value, field="cfg_scale")
    assert isinstance(redacted, str)
    assert not math.isfinite(float(redacted))


def test_redactValue_withFiniteNumber_leavesItAlone() -> None:
    # GIVEN an ordinary float:
    # THEN it passes through untouched (no stringification of valid numbers):
    assert redact_value(1.5, field="guidance_scale") == 1.5


def test_redactValue_withBytes_summarisesBySize() -> None:
    # GIVEN a raw-bytes input (a non-JSON body reaching the parse error):
    assert redact_value(b"\x00\x01\x02" * 10) == "<30 bytes omitted>"


def test_redactValue_withBodyDict_redactsAudioInsideIt() -> None:
    # GIVEN the issue-#78 shape: a missing-field error whose input is the *whole*
    # body, carrying the clip among ordinary fields:
    body = {"text": "hello", "audio_base64": BULK, "reference_text": "the transcript"}

    # WHEN the value is redacted without a bulk field name (the error is filed
    # against the body, not the clip):
    redacted = redact_value(body, field="body")

    # THEN the clip is counted, not echoed, and the fields the client needs to fix
    # its request are still there:
    assert redacted["audio_base64"] == f"<{len(BULK)} chars omitted>"
    assert redacted["text"] == "hello"
    assert redacted["reference_text"] == "the transcript"


def test_redactValue_withNestedBulkField_redactsAtDepth() -> None:
    # GIVEN a bulk field one level deeper (a sub-model's field, or a client that
    # nested its payload):
    value = {"outer": {"emotion_audio_base64": BULK, "note": "ok"}}

    # THEN the walk descends and applies the same rule:
    assert value["outer"]["emotion_audio_base64"] == BULK  # input untouched
    assert redact_value(value)["outer"]["emotion_audio_base64"] == f"<{len(BULK)} chars omitted>"
    assert redact_value(value)["outer"]["note"] == "ok"


def test_redactValue_withList_summarisesEachItem() -> None:
    # GIVEN a list input (e.g. an array parameter given strings):
    items = ["a", "b" * 500]

    # THEN every item goes through the same rules:
    redacted = redact_value(items, limit=10)
    assert redacted[0] == "a"
    assert redacted[1].startswith("b" * 10)


def test_redactValue_withAbsurdNesting_summarisesInsteadOfWalking() -> None:
    # GIVEN input nested deeper than any request model here goes:
    value: Any = {"leaf": BULK}
    for _ in range(30):
        value = {"deeper": value}

    # THEN the walk stops at the depth cap rather than walking a document:
    redacted = redact_value(value)
    probe: Any = redacted
    for _ in range(8):
        probe = probe["deeper"]
    assert probe == "<nested value omitted>"


# ---------------------------------------------------------------------------
# redact_validation_errors: the error list
# ---------------------------------------------------------------------------


def _error(**overrides: Any) -> dict[str, Any]:
    error = {
        "type": "missing",
        "loc": ("body", "text"),
        "msg": "Field required",
        "input": {"text": "", "audio_base64": BULK},
        "ctx": None,
        "url": "https://errors.pydantic.dev/2/v/missing",
    }
    error.update(overrides)
    return error


def test_redactValidationErrors_keepsPathMessageAndBounds() -> None:
    # GIVEN an error the client can only act on if loc/msg/ctx survive:
    error = _error(type="string_too_short", msg="String should have at least 1 character",
                   input="", ctx={"min_length": 1})

    # WHEN the list is redacted:
    redacted = redact_validation_errors([error])[0]

    # THEN everything except the input is untouched (the redactor neither
    # reorders loc nor converts it -- that is FastAPI's jsonable step's job):
    assert redacted["loc"] == ("body", "text")
    assert redacted["msg"] == "String should have at least 1 character"
    assert redacted["type"] == "string_too_short"
    assert redacted["ctx"] == {"min_length": 1}
    assert redacted["url"].startswith("https://errors.pydantic.dev/")


def test_redactValidationErrors_redactsFieldLevelAudioInput() -> None:
    # GIVEN an error filed directly against the clip (e.g. string_too_long):
    error = _error(type="string_too_long", loc=("body", "audio_base64"), input=BULK)

    # THEN the input is counted, never echoed:
    assert redact_validation_errors([error])[0]["input"] == f"<{len(BULK)} chars omitted>"


def test_redactValidationErrors_doesNotMutateTheExceptionsPayload() -> None:
    # GIVEN the exception's own error list:
    error = _error()
    errors = [error]

    # WHEN redacting:
    redacted = redact_validation_errors(errors)

    # THEN the caller's objects are exactly as they arrived (a handler that
    # rewrote them would corrupt the exception still held upstream):
    assert error["input"]["audio_base64"] == BULK
    assert errors == [error]
    assert redacted is not errors


def test_redactValidationErrors_withoutInputKey_doesNotInventOne() -> None:
    # GIVEN an error dict with no input at all (some pydantic shapes omit it):
    error = {"type": "model_type", "loc": ("body",), "msg": "Input should be a valid dictionary"}

    # THEN redaction adds no key that FastAPI would then advertise:
    assert "input" not in redact_validation_errors([error])[0]


def test_redactValidationErrors_beyondErrorCap_appendsSummaryMarker() -> None:
    # GIVEN a client that POSTed its whole object graph, one error per unknown key:
    errors = [
        _error(type="extra_forbidden", loc=("body", f"bogus_{i}"), input=i)
        for i in range(_MAX_ERRORS + 25)
    ]

    # WHEN the list is redacted:
    redacted = redact_validation_errors(errors)

    # THEN the response stays bounded and says so rather than silently dropping:
    assert len(redacted) == _MAX_ERRORS + 1
    assert "25 further validation error" in redacted[-1]["msg"]


# ---------------------------------------------------------------------------
# The HTTP surface
# ---------------------------------------------------------------------------


class _ClipRequest(BaseModel):
    """A miniature tts-serve request: bulk clip + a cross-field rule."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1)
    audio_base64: str = Field(..., min_length=1, max_length=CLIP_MAX_LENGTH)
    reference_text: str | None = None
    guidance_scale: float = Field(1.0, gt=0.0)

    @field_validator("guidance_scale")
    @classmethod
    def _must_be_finite(cls, value: float) -> float:
        # Mirrors the Breeze TTS 2 server: +inf sails straight through gt=0.0,
        # so finiteness needs its own check -- and it is what puts a non-finite
        # value into the error's input.
        if not math.isfinite(value):
            raise ValueError("guidance_scale must be a finite number")
        return value

    @model_validator(mode="after")
    def _transcript_needs_a_second_field(self) -> "_ClipRequest":
        if self.reference_text is not None and self.guidance_scale == 1.0:
            raise ValueError("guidance_scale must be raised to use a transcript")
        return self


def _app(*, withHandler: bool) -> FastAPI:
    app = FastAPI()

    @app.post("/synthesize")
    def synthesize(req: _ClipRequest) -> dict[str, str]:  # pragma: no cover - unreachable in tests
        return {"audio_base64": req.audio_base64}

    if withHandler:
        add_validation_error_handler(app)
    return app


@pytest.fixture
def client() -> TestClient:
    # No context manager: there is no lifespan here, and the engine servers'
    # convention is the same (entering it would load a model).
    return TestClient(_app(withHandler=True))


def _clipPayload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"text": "hello there", "audio_base64": BULK}
    payload.update(overrides)
    return payload


def test_synthesize_missingTextField_doesNotEchoTheClip(client: TestClient) -> None:
    # GIVEN a request rejected for a field other than the clip:
    payload = _clipPayload()
    del payload["text"]

    # WHEN it is posted:
    response = client.post("/synthesize", json=payload)

    # THEN the 422 still names the missing field but carries no audio:
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail[0]["type"] == "missing"
    assert detail[0]["loc"] == ["body", "text"]
    assert detail[0]["input"]["audio_base64"] == f"<{len(BULK)} chars omitted>"
    assert BULK not in response.text


def test_synthesize_crossFieldValidator_doesNotEchoTheClip(client: TestClient) -> None:
    # GIVEN a model-level (cross-field) failure -- the shape that measured
    # 9 MB in / 9 MB out in issue #78, because its input is the entire body:
    payload = _clipPayload(reference_text="the transcript", guidance_scale=1.0)

    # WHEN it is posted:
    response = client.post("/synthesize", json=payload)

    # THEN the actionable message survives and the body is bounded:
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail[0]["loc"] == ["body"]
    assert "guidance_scale must be raised" in detail[0]["msg"]
    assert BULK not in response.text
    assert len(response.content) < 500


def test_synthesize_oversizedClip_reportsSizeNotContents(client: TestClient) -> None:
    # GIVEN a clip rejected by the field's own max_length (a string_too_long
    # filed against the audio field itself):
    oversized = "A" * (CLIP_MAX_LENGTH + 4_000)
    payload = _clipPayload(audio_base64=oversized)

    # WHEN it is posted:
    response = client.post("/synthesize", json=payload)

    # THEN the error names the bound and reports the clip's size only:
    assert response.status_code == 422
    entry = response.json()["detail"][0]
    assert entry["loc"] == ["body", "audio_base64"]
    assert entry["ctx"] == {"max_length": CLIP_MAX_LENGTH}
    assert entry["input"] == f"<{len(oversized)} chars omitted>"
    assert oversized not in response.text

    # (The count itself is the one thing that still scales with the upload.)


def test_synthesize_nonFiniteNumber_yieldsRedactedInputInsteadOfA500(client: TestClient) -> None:
    # GIVEN a body carrying Infinity (Python's json encoder will emit it, and
    # pydantic rejects it with the offending value as its input):
    raw = '{"text": "hi", "audio_base64": "AAA", "guidance_scale": Infinity}'.encode()

    # WHEN it is posted:
    # THEN the client gets its 422 -- with FastAPI's default handler this same
    # request 500s, because the echoed inf cannot be JSON-serialized:
    response = client.post("/synthesize", content=raw, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["input"] == "inf"


def test_synthesize_malformedJson_isUnchangedButBounded(client: TestClient) -> None:
    # GIVEN a body that never becomes JSON at all:
    raw = b"{" + b"x" * 50_000

    # WHEN it is posted:
    response = client.post("/synthesize", content=raw, headers={"Content-Type": "application/json"})

    # THEN the parse error keeps its message and adds nothing of the body:
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "json_invalid"
    assert len(response.content) < 500


def test_synthesize_validRequest_stillReachesTheEndpoint(client: TestClient) -> None:
    # GIVEN a well-formed request (the redactor must not swallow real traffic):
    payload = _clipPayload(audio_base64="AAA", reference_text="hi", guidance_scale=2.0)

    # WHEN it is posted:
    response = client.post("/synthesize", json=payload)

    # THEN validation passes and the endpoint answers as before:
    assert response.status_code == 200
    assert response.json() == {"audio_base64": "AAA"}


def test_sharedSymbolsAreReExportedFromThePackageRoot() -> None:
    # Servers import the handler from `tts_engine_common` (never the submodule),
    # so it and its knob have to be re-exported -- the same reason test_core.py
    # pins RELEASE_VERSION in __all__.
    import tts_engine_common as package

    for name in (
        "add_validation_error_handler",
        "redact_validation_error",
        "redact_validation_errors",
        "redact_value",
        "is_bulk_field",
        "validation_error_response",
        "INPUT_PREVIEW_LIMIT",
    ):
        assert name in package.__all__, name
        assert hasattr(package, name), name


def test_addValidationErrorHandler_registersTheSharedHandler() -> None:
    # GIVEN an app that opted in:
    app = _app(withHandler=True)

    # THEN the RequestValidationError slot holds the one shared handler --
    # impl/tests/test_error_contract.py asserts the same thing of every server,
    # which only works while exactly one instance exists:
    assert app.exception_handlers[RequestValidationError] is redact_validation_error


def test_redactedResponse_isSmallerThanFastApisDefaultEcho(client: TestClient) -> None:
    # GIVEN the same invalid request sent to a server with the handler and one
    # without (FastAPI's default handler):
    payload = _clipPayload()
    del payload["text"]
    defaultClient = TestClient(_app(withHandler=False))

    guarded = client.post("/synthesize", json=payload)
    unguarded = defaultClient.post("/synthesize", json=payload)

    # THEN both are 422s of the same shape, but the default one re-transmits the
    # clip and the guarded one does not:
    assert guarded.status_code == unguarded.status_code == 422
    assert set(guarded.json()["detail"][0]) == set(unguarded.json()["detail"][0])
    assert BULK in unguarded.text
    assert BULK not in guarded.text
    assert len(guarded.content) < 200 < len(unguarded.content)


def test_synthesize_responseSizeDoesNotGrowWithTheClip(client: TestClient) -> None:
    # GIVEN the same mistake made with a small clip and a much larger one:
    small = _clipPayload(audio_base64="A" * 12)
    del small["text"]
    large = _clipPayload(audio_base64="A" * (CLIP_MAX_LENGTH - 1))
    del large["text"]

    # WHEN both are rejected:
    smallResponse = client.post("/synthesize", json=small)
    largeResponse = client.post("/synthesize", json=large)

    # THEN both answers are tiny, and the only thing that grew is the number of
    # digits needed to say how big the clip was (FastAPI's default grew
    # byte-for-byte with the upload):
    assert len(smallResponse.content) < 200
    assert len(largeResponse.content) < 200
    digitsDelta = len(str(len(large["audio_base64"]))) - len(str(len(small["audio_base64"])))
    assert len(largeResponse.content) - len(smallResponse.content) == digitsDelta
