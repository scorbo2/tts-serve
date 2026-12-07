"""Cross-server conformance tests for the docs/02 language contract.

Every server in impl/ speaks the same client-facing contract for the
``language`` parameter: two-letter lowercase codes, omitted/null/empty/
whitespace normalizes to ``en``, and anything else (full names, uppercase,
garbage, non-strings) is rejected with a 422 at the request boundary.

The per-server suites keep only what is genuinely engine-specific (enum
contents, capabilities shape, ...). This module asserts the shared half
exactly once per server, so a new server must be registered in ``SERVERS``
below before it can pass the suite with a half-implemented contract.
"""

import types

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

# (server module, does the engine offer an 'auto' auto-detection sentinel?)
SERVERS = [
    (server_chatterbox, False),
    (server_omnivoice, False),
    (server_qwen3TTS, True),
    (server_qwen3TTS_mlx, True),
    (server_fasterQwen3TTS, True),
    (server_dotsTTS, True),
    (server_indexTTS, False),
    (server_luxTTS, False),
    (server_ming3TTS, False),
    (server_ming3TTS_moe, False),
    (server_voxcpm, False),
    (server_breezeBlue, False),
    (server_pocketTTS, False),
    (server_audio8TTS, False),
    (server_kittenTTS, False),
    (server_velvetVoice, False),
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


@pytest.fixture(params=SERVERS, ids=SERVER_IDS)
def server_contract(request):
    """The (server module, auto_allowed) pair under test."""
    return request.param


@pytest.fixture
def client(server_contract):
    module, _ = server_contract
    # Deliberately NOT a context manager: entering it would run the FastAPI
    # lifespan, which loads the (stubbed) model.  Not needed for these tests.
    return TestClient(module.app)


@pytest.fixture
def fake_runtime(server_contract, monkeypatch):
    module, _ = server_contract
    # The union of the runtime attributes every synthesize handler touches
    # before its audio pre-flight (mirrors each per-server fake_runtime,
    # minus per-server specifics that the pre-flight never reads).
    monkeypatch.setattr(
        module, "_runtime", types.SimpleNamespace(sample_rate=24000, device="cpu")
    )


def _payload(module):
    # The two fields every server requires.  A real 3 s clip so the payload
    # is valid even for tests where the handler is expected to run (400
    # audio pre-flight); undecodable audio is swapped in where needed.
    payload = {"text": "Hello there", "audio_base64": b64(make_wav_bytes(3.0))}
    # qwen3-tts-mlx exposes ICL (advanced) mode only, so its reference
    # transcript is a hard requirement rather than an optional refinement.
    # BreezeBlue is the same: both of its supported modes (voice clone,
    # voice direction) condition on the clip and its exact transcript.
    # Ming-3.0-tts MoE: same story, its seed/multilingual cloning tasks are
    # in-context.  (faster-qwen3-tts defaults to x-vector mode, which
    # ignores it; ming3-tts 0.5b treats it as an optional refinement.)
    # Audio8: the processor refuses a reference clip without its transcript,
    # so the clip and the transcript are a package deal here too.
    if module in (
        server_qwen3TTS_mlx,
        server_breezeBlue,
        server_ming3TTS_moe,
        server_audio8TTS,
    ):
        payload["reference_text"] = "A short, exact transcript of the reference clip."
    return payload


def _undecodable_audio_payload(module):
    payload = _payload(module)
    payload["audio_base64"] = b64(b"this is definitely not audio")
    return payload


# ---------------------------------------------------------------------------
# Registration: every impl/server_*.py is covered by this contract.
# ---------------------------------------------------------------------------


def test_registeredServersCoverEveryImplServerScript():
    # GIVEN the server scripts on disk,
    # THEN this contract's registry covers exactly those modules -- a server
    # missing from SERVERS below is asserted about *nothing* here, and nothing
    # else in the suite notices it is missing.
    assertRegistryCoversEveryServerScript([module for module, _ in SERVERS])


# ---------------------------------------------------------------------------
# Model level: the null/empty -> 'en' convention (docs/02)
# ---------------------------------------------------------------------------


def test_model_omittedLanguage_defaultsToEnglish(server_contract):
    module, _ = server_contract
    request = module.SynthesisRequest(**_payload(module))
    assert request.language == "en"


@pytest.mark.parametrize("raw_language", [None, "", "   "])
def test_model_emptyLanguage_normalizesToEnglish(server_contract, raw_language):
    module, _ = server_contract
    request = module.SynthesisRequest(**_payload(module), language=raw_language)
    assert request.language == "en"


# ---------------------------------------------------------------------------
# HTTP level: non-conforming values are 422s at the request boundary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_language",
    [
        pytest.param("x?", id="garbage"),  # docs/02's canonical example
        pytest.param("EN", id="uppercase"),
        pytest.param("english", id="full-name"),  # the old free-form contract
        pytest.param(7, id="int"),
        pytest.param(["en"], id="list"),
        pytest.param({"code": "en"}, id="dict"),
        pytest.param(True, id="bool"),
    ],
)
def test_synthesize_language_nonConforming_rejected(server_contract, client, raw_language):
    module, _ = server_contract
    payload = _payload(module)
    payload["language"] = raw_language
    response = client.post("/synthesize", json=payload)
    assert response.status_code == 422
    # The error must point at the language field, not be some unrelated
    # validation failure:
    assert any("language" in err.get("loc", ()) for err in response.json()["detail"])


# ---------------------------------------------------------------------------
# HTTP level: conforming values pass validation (handler runs, 400 pre-flight)
# ---------------------------------------------------------------------------


def _valid_codes(module):
    """Codes the engine under test actually accepts.

    'en' is the contract default on every server; the other codes come from
    the server's advertised language list.  Engines without a fixed list
    (capabilities ``languages: null``) accept any two-letter code, so the
    historical arbitrary pair applies there.
    """
    languages = module.CAPABILITIES.languages
    if languages is None:
        return ["en", "fr", "de"]
    extras = [code for code in languages if code != "en"]
    return ["en", *extras[:2]]


def test_synthesize_language_validCode_passesValidation(server_contract, client, fake_runtime):
    # A conforming code must clear request validation; with undecodable
    # audio the handler then fails its 400 audio pre-flight — proving we
    # got past validation (actual synthesis needs a real model + GPU).
    module, _ = server_contract
    for code in _valid_codes(module):
        payload = _undecodable_audio_payload(module)
        payload["language"] = code
        assert client.post("/synthesize", json=payload).status_code == 400


def test_synthesize_language_autoSentinel_matchesDeclaration(server_contract, client, fake_runtime):
    module, auto_allowed = server_contract
    payload = _undecodable_audio_payload(module)
    payload["language"] = "auto"
    response = client.post("/synthesize", json=payload)
    if auto_allowed:
        # 'auto' cleared validation, so the handler ran and failed the 400
        # audio pre-flight — the same trick as the valid-code test above.
        assert response.status_code == 400
    else:
        # 'auto' is not a two-letter code; without auto-detection support
        # it must 422 at the boundary.
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# GET /capabilities: the contract is advertised in the document
# ---------------------------------------------------------------------------


def test_capabilities_language_contract(server_contract, client):
    doc = client.get("/capabilities").json()
    by_name = {p["name"]: p for p in doc["parameters"]}
    language = by_name["language"]
    assert language["type"] == "string"
    assert language["required"] is False
    # docs/02: null/empty means English — the default advertises it.
    assert language["default"] == "en"


# ---------------------------------------------------------------------------
# GET /capabilities: the enum is advertised in canonical (sorted) order
# ---------------------------------------------------------------------------


def test_capabilities_languageEnum_advertisedInCanonicalSortedOrder(server_contract, client):
    # Landmine guard, not cosmetics: CPython compares and hashes Literal by
    # the *frozenset* of its args, so pydantic's core-schema cache conflates
    # any two same-code-set Literals and the first-built model's schema wins
    # for *both* — silently reordering the enum one server advertises based
    # on which module happened to build its schema first.  The Ming pair
    # shipped exactly this bug (the MoE snapshot carried the 0.5b server's
    # code order), and it was invisible in full-suite runs because the
    # alphabetical import order matched the contaminated snapshot.
    #
    # This test derives the expected order from the document's own
    # ``languages`` list instead of a committed snapshot, so regenerating a
    # contaminated snapshot can never make it pass: every server must pin
    # its Literal to the sorted codes ('auto' first where offered).
    module, auto_allowed = server_contract
    doc = client.get("/capabilities").json()
    by_name = {p["name"]: p for p in doc["parameters"]}
    enum = by_name["language"]["enum"]

    languages = doc["languages"]
    if languages is None:
        # Documented docs/02 no-support case (lux/voxcpm/breeze/dots/
        # omnivoice): any well-formed code is accepted, the engine gets
        # nothing, and the free-form str field has no Literal to collide.
        assert enum is None
        return

    # The advertised list itself must be sorted, so neither half of the
    # document carries an order that could drift.
    assert languages == sorted(languages)

    expected_enum = ["auto", *sorted(languages)] if auto_allowed else sorted(languages)
    assert enum == expected_enum, (
        f"{module.__name__}: /capabilities language enum {enum} is not the "
        f"canonical order {expected_enum} — a pydantic Literal-cache collision "
        "or an unsorted Literal declaration; pin the Literal to sorted codes "
        "and regenerate the snapshot."
    )
