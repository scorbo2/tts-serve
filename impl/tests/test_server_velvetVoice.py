"""Tests for ``server_velvetVoice.py``.

These exercise the HTTP surface that does NOT require a real model:
/capabilities (snapshot), /health, the landing page, request-body validation
(422s), the reference-audio pre-flight (400s) and the synthesis path against a
fake engine.  Real synthesis needs the bundle download and is out of scope
here; the live check belongs to a GPU box (see impl/server_velvetVoice.md).

Two engine quirks are pinned here because they are the ones a client hits:

* references are **WAV only** — the engine reads them with
  ``scipy.io.wavfile``, so an MP3/OGG upload must be a 400 that says so
  rather than an opaque decode failure;
* the reference window is gated at **both** ends before staging, because the
  ceiling is a real engine limit (its 512 slot KV budget), not a formality.
"""

import os
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

import _bootstrap
import server_velvetVoice as srv
from helpers import b64, load_snapshot, make_wav_bytes


@pytest.fixture(scope="module")
def client():
    # Deliberately NOT used as a context manager: entering it would run the
    # FastAPI lifespan, which loads the (stubbed) engine.
    return TestClient(srv.app)


def _post(client, payload):
    return client.post("/synthesize", json=payload)


def _payload(**extra):
    return {"text": "Hello there", **extra}


def _clip_payload(**extra):
    return _payload(audio_base64=b64(make_wav_bytes(5.0)), **extra)


def _fake_runtime(monkeypatch, *, voices=frozenset({"alba", "anna", "vera"}), **kwargs):
    """Install a runtime with the metadata the pre-flight reads."""
    runtime = srv.VelvetVoiceRuntime(
        engine=None,
        sample_rate=kwargs.get("sample_rate", 48000),
        device=kwargs.get("device", "cuda"),
        voices=voices,
    )
    monkeypatch.setattr(srv, "_runtime", runtime)
    return runtime


# ---------------------------------------------------------------------------
# GET /capabilities -- snapshot (single source of truth: the Pydantic model)
# ---------------------------------------------------------------------------


def test_capabilities_matches_snapshot(client):
    response = client.get("/capabilities")
    assert response.status_code == 200
    assert response.json() == load_snapshot("velvet_voice_capabilities.json")


def test_capabilities_voice_sources_are_optional(client):
    doc = client.get("/capabilities").json()
    by_name = {p["name"]: p for p in doc["parameters"]}
    assert by_name["text"]["required"] is True
    # A clip is optional: presets and the bundle default need none.
    assert by_name["audio_base64"]["required"] is False
    assert by_name["voice"]["required"] is False
    assert doc["reference_audio"]["required"] is False
    # The engine conditions on the clip's audio alone, so the field is absent.
    assert "reference_text" not in by_name


def test_capabilities_advertises_the_wav_only_reference_window(client):
    # The engine hands reference paths to scipy.io.wavfile, which decodes
    # nothing else -- so unlike every other server in the fleet, this one
    # advertises a single container instead of wav/mp3/ogg/flac.
    spec = client.get("/capabilities").json()["reference_audio"]
    assert spec["formats"] == ["wav"]
    assert spec["min_duration_s"] == srv.MIN_PROMPT_DURATION_S
    assert spec["max_duration_s"] == srv.MAX_PROMPT_DURATION_S
    assert spec["min_duration_s"] < spec["max_duration_s"]


def test_capabilities_explain_the_shared_kv_budget(client):
    # The reference ceiling and the text budget are one number, not two: a
    # client that reads "max 40 s" and sends a long text needs to have been
    # warned in the document, not only in a 400 it hits later.
    spec = client.get("/capabilities").json()["reference_audio"]
    assert "shared with the generated text" in spec["note"]


def test_capabilities_advertise_no_languages_and_no_language_enum(client):
    # docs/02 no-support case: the engine has no language parameter, so the
    # code is accepted but never forwarded and there is nothing to advertise.
    doc = client.get("/capabilities").json()
    by_name = {p["name"]: p for p in doc["parameters"]}
    assert doc["languages"] is None
    assert by_name["language"]["enum"] is None
    assert doc["engine"] == "velvet-voice"
    assert doc["model"] == srv.MODEL_LABEL
    assert doc["device"] == srv.DEVICE
    assert doc["sample_rate"] == srv.SAMPLE_RATE


def test_capabilities_do_not_advertise_a_preset_voice_enum(client):
    # The preset names live in the *downloaded* bundle, not the installed
    # package (the engine excludes its own information/ directory), so a
    # committed enum would be a list that can drift from the checkpoint.
    by_name = {p["name"]: p for p in client.get("/capabilities").json()["parameters"]}
    assert by_name["voice"]["enum"] is None
    assert by_name["voice"]["type"] == "string"


# ---------------------------------------------------------------------------
# GET /health and the landing page
# ---------------------------------------------------------------------------


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["serverType"] == "VelvetVoice"
    assert body["device"] == srv.DEVICE
    assert body["model"] == srv.MODEL_LABEL
    # Pinning to the shared constant (not a literal) keeps this
    # release-proof while still catching a server that forgot to wire it in.
    assert body["version"] == srv.RELEASE_VERSION


def test_root_landing_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "VelvetVoice" in response.text
    assert "/synthesize" in response.text


# ---------------------------------------------------------------------------
# POST /synthesize -- request-body validation (422)
# ---------------------------------------------------------------------------


def test_unknown_field_rejected(client):
    assert _post(client, _payload(bogus_field=1)).status_code == 422


def test_reference_text_is_not_a_field(client):
    # Deliberately absent (the engine has no use for a transcript) -> 422,
    # not silently ignored.
    assert _post(client, _clip_payload(reference_text="hi")).status_code == 422


def test_missing_text_rejected(client):
    assert _post(client, {}).status_code == 422


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_or_whitespace_text_rejected(client, text):
    assert _post(client, {"text": text}).status_code == 422


def test_empty_audio_rejected(client):
    assert _post(client, _payload(audio_base64="")).status_code == 422


def test_clip_and_preset_together_rejected(client):
    # The engine takes exactly one voice source per request.
    response = _post(client, _clip_payload(voice="alba"))
    assert response.status_code == 422
    assert "mutually exclusive" in str(response.json()["detail"])


@pytest.mark.parametrize("seed", [0, -1, 1001, 1_000_000])
def test_seed_out_of_range_rejected(client, seed):
    assert _post(client, _payload(seed=seed)).status_code == 422


@pytest.mark.parametrize("language", ["x?", "EN", "english", "auto", 7])
def test_malformed_language_rejected(client, language):
    assert _post(client, _payload(language=language)).status_code == 422


# ---------------------------------------------------------------------------
# POST /synthesize -- reference-audio pre-flight (400)
# ---------------------------------------------------------------------------


def test_non_wav_container_rejected_before_decoding(client, monkeypatch):
    # GIVEN an MP3-ish upload: the engine reads references with
    # scipy.io.wavfile, so this can never work -- and the message has to say
    # what to do about it, not just that a decode failed.
    _fake_runtime(monkeypatch)
    mp3_ish = b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\x00" * 64

    # WHEN it is posted, THEN the container check fires first,
    response = _post(client, _payload(audio_base64=b64(mp3_ish)))
    assert response.status_code == 400
    assert "must be a WAV file" in response.json()["detail"]


def test_undecodable_audio_rejected(client, monkeypatch):
    _fake_runtime(monkeypatch)
    response = _post(client, _payload(audio_base64=b64(b"RIFF\x00\x00\x00\x00WAVEgarbage")))
    assert response.status_code == 400
    assert "Could not decode" in response.json()["detail"]


def test_too_short_audio_rejected(client, monkeypatch):
    _fake_runtime(monkeypatch)
    response = _post(client, _payload(audio_base64=b64(make_wav_bytes(0.3))))
    assert response.status_code == 400
    assert "at least" in response.json()["detail"]


def test_too_long_audio_rejected_before_staging(client, monkeypatch):
    # GIVEN the engine's KV ceiling and a clip past it,
    _fake_runtime(monkeypatch)
    staged = []

    def record(raw, directory):
        staged.append((raw, directory))
        return "staged.wav"

    monkeypatch.setattr(srv, "write_temp_audio", record)

    # WHEN the clip is posted, THEN it is refused without ever being written
    # to disk (the same lesson as KittenTTS #81: an advertised window has to
    # be enforced where staging would otherwise happen).
    response = _post(
        client,
        _payload(audio_base64=b64(make_wav_bytes(srv.MAX_PROMPT_DURATION_S + 1.0))),
    )
    assert response.status_code == 400
    assert "at most" in response.json()["detail"]
    assert staged == []


def test_invalid_base64_rejected(client, monkeypatch):
    _fake_runtime(monkeypatch)
    response = _post(client, _payload(audio_base64="!!!not base64!!!"))
    assert response.status_code == 400
    assert "Invalid base64" in response.json()["detail"]


# ---------------------------------------------------------------------------
# POST /synthesize -- with a fake engine installed
# ---------------------------------------------------------------------------


class _FakeAudio:
    """Quacks like the torch tensor chain the handler flattens."""

    def __init__(self, n=48000):
        self._n = n

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self

    def reshape(self, *_):
        return [0.0] * self._n


class _FakeResult:
    def __init__(self, sample_rate=48000):
        self.waveforms = [_FakeAudio()]
        self.sample_rate = sample_rate


class _FakeTTS:
    """The two engine calls the handler makes: use_voice(), generate()."""

    def __init__(self):
        self.voices_requested = []
        self.generations = []

    def use_voice(self, source):
        self.voices_requested.append(source)

    def generate(self, texts, *, seed):
        self.generations.append((list(texts), seed))
        return _FakeResult()


class _FakeEngine:
    def __init__(self):
        self.tts = _FakeTTS()


@pytest.fixture
def fake_engine(monkeypatch):
    engine = _FakeEngine()
    monkeypatch.setattr(
        srv,
        "_runtime",
        srv.VelvetVoiceRuntime(
            engine=engine,
            sample_rate=48000,
            device="cuda",
            voices=frozenset({"alba", "anna", "vera"}),
        ),
    )
    monkeypatch.setattr(srv, "numpy_to_wav_bytes", lambda a, sr: b"RIFF-fake-wav")
    yield engine


def test_synthesize_without_voice_uses_the_bundle_default(client, fake_engine):
    assert _post(client, _payload()).status_code == 200
    assert fake_engine.tts.voices_requested == [srv.DEFAULT_VOICE]
    assert fake_engine.tts.generations[0][0] == ["Hello there"]


def test_synthesize_preset_voice_is_forwarded(client, fake_engine):
    assert _post(client, _payload(voice="anna")).status_code == 200
    assert fake_engine.tts.voices_requested == ["anna"]


def test_synthesize_unknown_preset_voice_is_400_and_names_the_alternatives(
    client, fake_engine
):
    response = _post(client, _payload(voice="not_a_voice"))
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "not_a_voice" in detail
    # The client is told what the bundle does offer, not just that it failed.
    assert "alba" in detail
    assert fake_engine.tts.voices_requested == []


def test_synthesize_clip_is_staged_to_a_temp_file_and_cleaned_up(
    client, fake_engine, monkeypatch
):
    staged = []
    removed = []

    def record(raw, directory):
        staged.append((raw, directory))
        return "staged.wav"

    monkeypatch.setattr(srv, "write_temp_audio", record)
    monkeypatch.setattr(srv, "cleanup_temp", removed.append)

    assert _post(client, _clip_payload()).status_code == 200
    assert fake_engine.tts.voices_requested == ["staged.wav"]
    assert len(staged) == 1 and removed == ["staged.wav"]


def test_synthesize_clip_is_cleaned_up_even_when_generation_fails(
    client, fake_engine, monkeypatch
):
    removed = []
    monkeypatch.setattr(srv, "cleanup_temp", removed.append)

    def boom(*_a, **_k):
        raise RuntimeError("engine blew up")

    monkeypatch.setattr(fake_engine.tts, "generate", boom)
    assert _post(client, _clip_payload()).status_code == 500
    assert len(removed) == 1


def test_synthesize_seed_is_forwarded_and_echoed(client, fake_engine):
    body = _post(client, _payload(seed=42)).json()
    assert body["seed"] == 42
    assert fake_engine.tts.generations[0][1] == 42


def test_synthesize_omitted_seed_is_random_in_range_and_echoed(client, fake_engine):
    body = _post(client, _payload()).json()
    assert srv.SEED_MIN <= body["seed"] <= srv.SEED_MAX
    assert fake_engine.tts.generations[0][1] == body["seed"]


def test_synthesize_response_shape(client, fake_engine):
    body = _post(client, _payload()).json()
    assert set(body) == {"audio_base64", "sample_rate", "seed", "time_used", "rtf", "fid"}
    assert body["sample_rate"] == 48000
    assert body["fid"]


def test_synthesize_language_accepted_but_not_forwarded(client, fake_engine):
    # docs/02: a no-language engine ignores the client's code without error.
    assert _post(client, _payload(language="fr")).status_code == 200
    assert len(fake_engine.tts.generations) == 1


def test_synthesize_engine_value_error_on_the_voice_is_400(
    client, fake_engine, monkeypatch
):
    # GIVEN the engine rejecting the reference (past its KV budget, a
    # non-finite sample, ...) with its own ValueError,
    def refuse(source):
        raise ValueError("Voice reference exceeds available KV capacity.")

    monkeypatch.setattr(fake_engine.tts, "use_voice", refuse)

    # THEN the client gets a 400 quoting the engine, not a 500,
    response = _post(client, _clip_payload())
    assert response.status_code == 400
    assert "KV capacity" in response.json()["detail"]


def test_synthesize_shared_kv_budget_overflow_is_400_and_says_what_to_do(
    client, fake_engine, monkeypatch
):
    # GIVEN a reference clip and a text that together overflow the engine's
    # 512 slot KV budget -- measured live: a 35 s clip plus twenty sentences
    # does it, while either alone is fine,
    def overflow(*_a, **_k):
        raise ValueError(
            "A text chunk or voice prompt exceeds KV capacity. "
            "Use shorter sentences or increase capacity when constructing VelvetTTS."
        )

    monkeypatch.setattr(fake_engine.tts, "generate", overflow)

    # WHEN the request runs, THEN it is a 400 -- and the engine's own advice
    # ("increase capacity") is not something a REST client can act on, so the
    # message has to name the fix that is available,
    response = _post(client, _clip_payload())
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "KV capacity" in detail
    assert "share the engine's KV budget" in detail


def test_synthesize_engine_failure_is_500_naming_the_request(
    client, fake_engine, monkeypatch
):
    def boom(*_a, **_k):
        raise RuntimeError("engine blew up")

    monkeypatch.setattr(fake_engine.tts, "generate", boom)

    response = _post(client, _payload())
    assert response.status_code == 500
    detail = response.json()["detail"]
    assert "engine blew up" in detail
    # Every 500 names the request id its log lines are labelled with.
    assert "[fid " in detail


# ---------------------------------------------------------------------------
# Preset-voice discovery
# ---------------------------------------------------------------------------


def test_preset_voices_reads_the_loaded_bundle():
    class _Tts:
        _bundle_data = {"voices": {"alba": {}, "anna": {}}}

    class _Engine:
        tts = _Tts()

    assert srv._preset_voices(_Engine()) == frozenset({"alba", "anna"})


def test_preset_voices_is_none_when_the_engine_exposes_no_bundle():
    # An engine that stopped carrying a private bundle attribute must degrade
    # to "we cannot check", never to "every voice is invalid".
    class _Engine:
        tts = object()

    assert srv._preset_voices(_Engine()) is None


def test_unknown_voice_is_accepted_when_the_bundle_cannot_be_read(client, monkeypatch):
    # GIVEN an engine that exposes no bundle to read,
    monkeypatch.setattr(
        srv,
        "_runtime",
        srv.VelvetVoiceRuntime(
            engine=_FakeEngine(), sample_rate=48000, device="cuda", voices=None
        ),
    )
    monkeypatch.setattr(srv, "numpy_to_wav_bytes", lambda a, sr: b"RIFF-fake-wav")

    # WHEN a voice arrives that the server cannot check, THEN it is passed
    # through: the engine gets to decide, and the server does not invent a
    # rejection it cannot support.
    assert _post(client, _payload(voice="who_knows")).status_code == 200


# ---------------------------------------------------------------------------
# Config validation (import-time, fail-fast)
# ---------------------------------------------------------------------------


def _import_with_env(*, print_expr: str = "s.MODEL_LABEL", **env):
    full = dict(os.environ)
    full.update(env)
    full["PYTHONPATH"] = os.pathsep.join(
        [str(_bootstrap.COMMON_SRC), str(_bootstrap.IMPL_DIR), str(_bootstrap.STUBS_DIR)]
    )
    return subprocess.run(
        [sys.executable, "-c", f"import server_velvetVoice as s; print({print_expr})"],
        env=full,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_defaults_are_the_documented_ones():
    result = _import_with_env(
        print_expr="(s.MODEL_LABEL, s.SAMPLE_RATE, s.BUNDLE, s.CODEC, s.FLOW_GAIN, s.DEFAULT_VOICE)"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == (
        "('YatharthS/VelvetVoice-small', 48000, 'small', '48k', 1.1, 'alba')"
    )


def test_mini_bundle_selects_the_seven_million_model():
    result = _import_with_env(
        print_expr="(s.MODEL_LABEL, s.SAMPLE_RATE)", VELVETVOICE_BUNDLE="mini"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "('YatharthS/VelvetVoice-mini', 48000)"


def test_24k_codec_halves_the_sample_rate():
    result = _import_with_env(print_expr="s.SAMPLE_RATE", VELVETVOICE_CODEC="24k")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "24000"


@pytest.mark.parametrize(
    "env_var,bad_value",
    [
        ("VELVETVOICE_BUNDLE", "nano"),
        ("VELVETVOICE_CODEC", "96k"),
        ("VELVETVOICE_FLOW_GAIN", "0"),
        ("VELVETVOICE_FLOW_GAIN", "abc"),
        ("VELVETVOICE_CACHE_DIR", "   "),
    ],
)
def test_bad_config_fails_fast_at_import(env_var, bad_value):
    result = _import_with_env(**{env_var: bad_value})
    assert result.returncode != 0
    assert env_var in result.stderr


def test_device_index_is_passed_through_to_the_engine():
    # The engine builds torch.device(device) and keeps .index, so an ordinal
    # really addresses a second GPU -- unlike LuxTTS, which hard-codes 0.
    result = _import_with_env(print_expr="s.DEVICE", VELVETVOICE_DEVICE="cuda:1")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "cuda:1"


def test_unsupported_device_family_fails_fast():
    # The engine rejects anything that is not cpu or cuda -- MPS included.
    result = _import_with_env(VELVETVOICE_DEVICE="mps")
    assert result.returncode != 0
    assert "VELVETVOICE_DEVICE" in result.stderr