"""Cross-server conformance tests for the capabilities document's bound flags.

Issue #95 is the whole reason this file exists.  Six engines cannot sample at
``temperature = 0`` (they divide their logits by it, or hand it to Hugging Face's
``TemperatureLogitsWarper``, which refuses outright), so the request models say
``gt=0.0`` — and the capabilities document, which used to collapse ``gt=`` and
``ge=`` into a bare ``min``, advertised ``min: 0.0`` as though 0 were selectable.
A client rendering a spinner from that document offered the exact value the
server 422s.  The document now carries ``min_exclusive`` / ``max_exclusive``
(docs/01 §4), and *those flags are the contract*: a UI is entitled to believe
them without reading a single line of server code.

So the rule asserted once here, for every server:

    a bound the document marks exclusive is a value the server rejects.

Not "the model says ``gt=``" — the *published document* and the *server's
behaviour* agreeing, which is the only pairing a client can rely on.  Eleven
fields advertise an exclusive bound today and each has a hand-written
zero-rejection test in its own server's suite; this file is what stops the
twelfth from needing a human to remember.

The 422 is matched on ``loc`` and ``type``, not merely on the status code: a
payload missing another required field also 422s, and a test that passes because
of the *wrong* field is worse than no test.  Anything that is not a bound
complaint about the field under test fails the test with the response body
attached, which is also how a broken base payload announces itself.

The reverse direction — an unflagged bound really does accept its own value —
is pinned in ``tts-engine-common/tests/test_derive.py``, where the derivation
lives.  Asserting it here too would mean faking a runtime for every server to
get past validation, to re-test a rule another file already owns.

A new server must be registered in ``SERVER_MODULES`` below;
``test_registeredServersCoverEveryImplServerScript`` fails the gap even when the
new server's own suite passes.
"""

import pytest
from fastapi.testclient import TestClient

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
import server_velvetVoice
import server_voxcpm
from helpers import assertRegistryCoversEveryServerScript, b64, make_wav_bytes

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
    server_velvetVoice,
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
    "velvet-voice",
]

# Pydantic's numeric bound-violation types.  A 422 of any other type about a
# field is a *different* complaint (a cross-field rule, a required pairing) and
# says nothing about whether this bound excludes its own value.
_BOUND_ERROR_TYPES = frozenset(
    {"greater_than", "greater_than_equal", "less_than", "less_than_equal"}
)


@pytest.fixture(params=SERVER_MODULES, ids=SERVER_IDS)
def server_module(request):
    """The server module under test."""
    return request.param


@pytest.fixture
def client(server_module):
    # Deliberately NOT used as a context manager: entering it would run the
    # FastAPI lifespan, which loads the (stubbed) model.  Every assertion here
    # happens at request validation, which runs before the handler, so nothing
    # needs a GPU.
    return TestClient(server_module.app, raise_server_exceptions=False)


def _base_payload(doc: dict) -> dict:
    """The smallest request this server's own schema can accept.

    Built from the served capabilities rather than one fixed dict, because
    ``extra="forbid"`` turns a field one engine has and another does not into a
    422 of its own: ``reference_text`` is required on some engines and an
    unknown field on the rest.  Audio duration does not matter — a bound
    violation is answered at validation, long before any pre-flight runs.
    """
    names = {param["name"] for param in doc["parameters"]}
    payload = {"text": "Hello there"}
    if "audio_base64" in names:
        payload["audio_base64"] = b64(make_wav_bytes(3.0))
    if "reference_text" in names:
        payload["reference_text"] = "A short, exact transcript of the reference clip."
    return payload


def _document(client) -> dict:
    response = client.get("/capabilities")
    assert response.status_code == 200, response.text
    return response.json()


def _exclusive_bounds(doc: dict) -> list[tuple[dict, str, float]]:
    """Every advertised exclusive bound as ``(param spec, side, value)``."""
    bounds = []
    for spec in doc["parameters"]:
        for side in ("min", "max"):
            if spec[f"{side}_exclusive"] and spec[side] is not None:
                bounds.append((spec, side, _as_wire_type(spec, spec[side])))
    return bounds


def _as_wire_type(spec: dict, value) -> float | int:
    """The bound as a client would send it — an int for an integer field.

    Pydantic's lax mode would coerce ``1.0`` to ``1`` anyway, but sending the
    type the document advertises keeps a future strict-mode change from turning
    this file into a test of coercion rather than of bounds.
    """
    return int(value) if spec["type"] == "integer" else float(value)


def _bound_complaints(response, field: str) -> list[dict]:
    """The 422 entries that are *this field's* bound complaints, if any."""
    if response.status_code != 422:
        return []
    errors = response.json().get("detail", [])
    return [
        error
        for error in errors
        if error.get("type") in _BOUND_ERROR_TYPES
        and list(error.get("loc", []))[-1:] == [field]
    ]


def test_registeredServersCoverEveryImplServerScript():
    # GIVEN the servers on disk / THEN this contract's registry covers exactly
    # those modules.
    assertRegistryCoversEveryServerScript(SERVER_MODULES)


def test_the_fleet_actually_advertises_exclusive_bounds():
    # GIVEN every server:
    # WHEN their documents are collected,
    # THEN at least one bound is flagged exclusive.  Without this, a derivation
    # that stopped emitting the flags would leave all sixteen per-server tests
    # below passing over an empty list -- a green suite that checks nothing,
    # which is the failure mode issue #95 started with.
    flagged = {}
    for module in SERVER_MODULES:
        doc = _document(TestClient(module.app))
        flagged[module.__name__] = [
            f"{spec['name']}.{side}" for spec, side, _ in _exclusive_bounds(doc)
        ]
    total = sum(len(bounds) for bounds in flagged.values())
    assert total, f"no server advertises an exclusive bound; flags are broken: {flagged}"


def test_every_advertised_exclusive_bound_is_rejected_at_its_own_value(server_module, client):
    # GIVEN the document this server serves,
    doc = _document(client)
    bounds = _exclusive_bounds(doc)
    wrong = []

    # WHEN each flagged bound's own value is posted,
    for spec, side, value in bounds:
        response = client.post("/synthesize", json={**_base_payload(doc), spec["name"]: value})
        # THEN the server rejects it *as a bound violation on that field* -- the
        # loc and type are what prove the 422 is about this bound rather than
        # about some other field the payload also upset.
        if not _bound_complaints(response, spec["name"]):
            wrong.append(
                f"{spec['name']}: {side}={value} documented exclusive, "
                f"server answered {response.status_code} "
                f"{response.json() if response.status_code != 200 else '(accepted)'}"
            )

    assert not wrong, (
        f"{server_module.__name__}: the capabilities document marks these bounds "
        f"exclusive but the server does not reject them, so a client would offer "
        f"values it 422s (checked {len(bounds)} flagged bound(s)):\n  "
        + "\n  ".join(wrong)
    )
