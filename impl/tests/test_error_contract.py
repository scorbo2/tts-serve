"""Cross-server conformance tests for 422 error bodies (issue #78).

Every tts-serve server accepts a multi-megabyte base64 voice clip in the
request body, and Pydantic v2 puts the *submitted input* in every validation
error -- which for a missing field, an extra field, or a model (cross-field)
validator means the **entire body**, clip included.  FastAPI's default
``RequestValidationError`` handler therefore answered a typo with a response
that re-transmitted the user's reference recording (9,066,706 bytes in,
9,066,923 bytes out) and copied it into every error tracker, debug proxy and
log shipper downstream of the server.

The fix lives once in ``tts_engine_common.errors`` (bulk fields are counted,
not echoed; other inputs are previewed; body dicts are walked) and each server
wires it up with ``add_validation_error_handler(app)``.  This module is what
keeps all fifteen servers wired:

* the ``RequestValidationError`` slot of every app holds *the* shared handler
  (a per-server copy would be a copy that can drift, and it is not checkable
  by identity -- which is why the handler is a module-level function);
* a rejected request never gets its clip back, whatever field the error was
  filed against, on every audio-carrying field the server advertises;
* the 422 is still actionable: it names the field and the rule it broke.

A new server must be registered in ``SERVER_MODULES`` below;
``test_registeredServersCoverEveryImplServerScript`` fails the gap even when the
new server's own suite passes.

What is deliberately *not* exercised here: the oversized-clip path (a request
over the advertised ``max_length`` of 10 MB).  That needs a 10 MB upload per
server for one assertion, so it runs once against a real server in
``test_server_omnivoice.py`` and once against the shared model in
``tts-engine-common/tests/test_errors.py``.
"""

from pathlib import Path

import pytest
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient

from tts_engine_common import redact_validation_error

import server_audio8TTS
import server_breezeBlue
import server_chatterbox
import server_dotsTTS
import server_fasterQwen3TTS
import server_indexTTS
import server_kittenTTS
import server_luxTTS
import server_ming3TTS
import server_ming3TTS_moe
import server_omnivoice
import server_pocketTTS
import server_qwen3TTS
import server_qwen3TTS_mlx
import server_voxcpm

SERVER_MODULES = [
    server_chatterbox,
    server_omnivoice,
    server_qwen3TTS,
    server_qwen3TTS_mlx,
    server_fasterQwen3TTS,
    server_dotsTTS,
    server_indexTTS,
    server_luxTTS,
    server_ming3TTS,
    server_ming3TTS_moe,
    server_voxcpm,
    server_breezeBlue,
    server_pocketTTS,
    server_audio8TTS,
    server_kittenTTS,
]
SERVER_IDS = [
    "chatterbox",
    "omnivoice",
    "qwen3-tts",
    "qwen3-tts-mlx",
    "faster-qwen3-tts",
    "dots-tts",
    "index-tts",
    "lux-tts",
    "ming3-tts",
    "ming3-tts-moe",
    "voxcpm",
    "breeze-blue",
    "pocket-tts",
    "audio8-tts",
    "kitten-tts",
]

# Stands in for a reference clip.  Well inside every server's MAX_AUDIO_B64_LEN,
# so the request fails for the mistake under test and not for its size.
FAKE_CLIP = "A" * 50_000

# Ceiling for a 422 body.  The payloads above are tens of kilobytes; an
# unredacted answer is the same size as the request, so this is not close.
MAX_422_BODY_BYTES = 2_000


@pytest.fixture(params=SERVER_MODULES, ids=SERVER_IDS)
def server_module(request):
    """The server module under test."""
    return request.param


@pytest.fixture
def client(server_module):
    # Deliberately NOT a context manager: entering it would run the FastAPI
    # lifespan, which loads the (stubbed) model.
    return TestClient(server_module.app, raise_server_exceptions=False)


def _detail(response):
    """The 422's error list (asserting the shape clients parse along the way)."""
    body = response.json()
    assert isinstance(body, dict) and set(body) == {"detail"}
    assert isinstance(body["detail"], list) and body["detail"]
    return body["detail"]


def test_registeredServersCoverEveryImplServerScript():
    # GIVEN the servers on disk / THEN this contract's registry covers exactly
    # those modules -- the same trap test_language_contract documents.
    implDir = Path(server_omnivoice.__file__).parent
    onDisk = sorted(path.stem for path in implDir.glob("server_*.py"))
    assert sorted(module.__name__ for module in SERVER_MODULES) == onDisk


def test_appRegistersSharedValidationErrorHandler(server_module):
    # GIVEN any server app:
    # THEN the RequestValidationError slot holds the one shared handler -- not a
    # per-server copy, and not FastAPI's echoing default:
    handler = server_module.app.exception_handlers.get(RequestValidationError)
    assert handler is redact_validation_error, (
        f"{server_module.__name__} must call add_validation_error_handler(app)"
    )


def test_missingTextField_422NamesFieldWithoutEchoingClip(server_module, client):
    # GIVEN a request that omits a required field next to a large reference clip
    # (the Pydantic v2 'missing' error carries the whole body as its input):
    payload = {"audio_base64": FAKE_CLIP, "not_a_real_field": True}

    # WHEN it is rejected:
    response = client.post("/synthesize", json=payload)

    # THEN the answer names the missing field, and never repeats the clip:
    assert response.status_code == 422
    detail = _detail(response)
    missing = [entry for entry in detail if entry["type"] == "missing"]
    assert missing, "expected a 'missing' error for the omitted text field"
    assert [entry for entry in missing if entry["loc"][-1] == "text"]
    assert FAKE_CLIP not in response.text
    assert len(response.content) < MAX_422_BODY_BYTES


def test_extraForbiddenBulkValue_422NamesFieldAndPreviewsValue(server_module, client):
    # GIVEN a large payload submitted under a name no server knows (D5:
    # extra="forbid" must stay loud -- redaction must not quieten it), next to a
    # clip.  'bogus_field' because 'exaggeration' is a real Chatterbox parameter,
    # and a typo that happens to exist is not a typo.  Unlike a scalar typo, an
    # extra_forbidden error's input *is* the submitted value, so this is the
    # generic-preview rule's turn rather than the bulk-field rule's.
    payload = {"text": "hello there", "audio_base64": FAKE_CLIP, "bogus_field": FAKE_CLIP}

    # WHEN it is rejected:
    response = client.post("/synthesize", json=payload)

    # THEN the error still names the offending field, and its input is a preview
    # that reports the real size without carrying it:
    assert response.status_code == 422
    detail = _detail(response)
    extra = [
        entry for entry in detail if entry["type"] == "extra_forbidden" and entry["loc"][-1] == "bogus_field"
    ]
    assert extra, f"expected extra_forbidden to name bogus_field: {detail}"
    assert extra[0]["input"].startswith("AAAA")
    assert extra[0]["input"].endswith(f"\u2026 ({len(FAKE_CLIP)} chars)")
    assert FAKE_CLIP not in response.text
    assert len(response.content) < MAX_422_BODY_BYTES


def test_bulkAudioFields_areReportedAsCountsOnly(server_module, client):
    # GIVEN every parameter this server advertises as a base64 payload
    # (audio_base64 everywhere, plus IndexTTS's emotion_audio_base64):
    audioFields = [
        param["name"]
        for param in client.get("/capabilities").json()["parameters"]
        if param["name"].endswith("audio_base64")
    ]
    assert audioFields, "every tts-serve server advertises at least one audio payload"

    for name in audioFields:
        # WHEN a request carrying that clip is rejected for something else
        # (text omitted, so the error's input is the whole body):
        response = client.post("/synthesize", json={name: FAKE_CLIP})

        # THEN none of the server's 422s repeat the clip:
        assert response.status_code == 422, f"{name}"
        assert FAKE_CLIP not in response.text, f"{name} was echoed back"
        assert len(response.content) < MAX_422_BODY_BYTES, f"{name}"


def test_undecodableJsonBody_422StaysSmall(server_module, client):
    # GIVEN a body that never becomes JSON at all (a parse error's loc/ctx must
    # survive the redactor on every server):
    raw = b'{"text": "' + b"x" * 50_000

    # WHEN it is posted:
    response = client.post("/synthesize", content=raw, headers={"Content-Type": "application/json"})

    # THEN the client is told its JSON is broken, briefly:
    assert response.status_code == 422
    detail = _detail(response)
    assert detail[0]["type"] == "json_invalid"
    assert len(response.content) < MAX_422_BODY_BYTES


def test_scalarValidationError_422StillShowsTheOffendingValue(server_module, client):
    # GIVEN a small, ordinary mistake next to a large clip: a seed just outside
    # the bound this server advertises.  Redaction is about payloads, not about
    # hiding what the client actually got wrong.
    seedSpec = {p["name"]: p for p in client.get("/capabilities").json()["parameters"]}["seed"]
    assert seedSpec["min"] is not None or seedSpec["max"] is not None
    badSeed = int(seedSpec["min"]) - 1 if seedSpec["min"] is not None else int(seedSpec["max"]) + 1

    # WHEN it is rejected:
    response = client.post(
        "/synthesize", json={"text": "hello there", "audio_base64": FAKE_CLIP, "seed": badSeed}
    )

    # THEN the error still carries the bad value and the bound it broke:
    assert response.status_code == 422
    detail = _detail(response)
    seedErrors = [entry for entry in detail if entry["loc"][-1] == "seed"]
    assert seedErrors, f"expected a bound violation for seed: {detail}"
    assert seedErrors[0]["input"] == badSeed
    assert seedErrors[0]["ctx"]
    assert FAKE_CLIP not in response.text
