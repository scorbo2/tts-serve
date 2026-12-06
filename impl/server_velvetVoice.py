"""
FastAPI REST server for VelvetVoice (github.com/ysharma3501/VelvetVoice).

VelvetVoice is a lightweight one-step flow-matching TTS stack built on
Pocket-TTS: a 7M ("mini") or 18M ("small") speech LM over a MioCodec
tokenizer, with a LavaSR enhancer that upsamples to 48 kHz whenever the codec
is "48k".  The engine reports 60x-600x realtime on GPU and 2x-20x on CPU.

The voice comes from one of three places, in this order:
  1. ``audio_base64`` -- a reference clip, cloned zero-shot;
  2. ``voice``        -- one of the model bundle's preset voices;
  3. neither          -- the bundle's default voice ("alba").
``audio_base64`` and ``voice`` are mutually exclusive (422 if both are given).

Reference clips are **WAV only**: the engine reads them with
``scipy.io.wavfile`` (velvet_tts/_audio.py), which has no idea about MP3, OGG
or FLAC.  A clip of another container is a 400 naming that, not an opaque
decode failure from inside the model load.

The clip length is gated at both ends before it is staged: the engine's 512
slot KV budget is what caps it (see MAX_PROMPT_DURATION_S below), and a clip
outside the window is a 400 rather than a ValueError from ``use_voice()``.

There is no ``reference_text``: the engine conditions on the clip's audio
alone, so a request carrying one is a 422.

The engine has no language parameter -- its checkpoint is English
(``english_18m_2026-10``) and its reference retriever is an English embedding
model -- so ``language`` is accepted for API consistency (docs/02) and never
forwarded; ``/capabilities`` advertises ``languages: null``.

Two of the engine's headline features are deliberately **not** exposed here:
neural text normalization (``velvet.normalize()``, which needs a llama.cpp
GGUF loaded alongside the model) and text-prompted voice generation
(``velvet.generate_voice()`).  Both live behind the engine's ``load_mode``
and both are documented in server_velvetVoice.md; this server loads
``load_mode="tts"``, the engine's own low-memory configuration.

``seed`` is meaningful and reproducible: the engine seeds its own sampler from
the seed argument it is handed (velvet_tts/_runtime.py), so the same seed,
text and voice give identical audio.  Measured bit-identical on CUDA.

Model weights are downloaded from HuggingFace (YatharthS/VelvetVoice) into a
local cache directory on first start; after that the server runs fully
offline.

Configuration (environment variables):
    VELVETVOICE_DEVICE      Device to load the model on: 'auto', 'cpu', 'cuda'
                            or 'cuda:<index>'.  Default: cuda.  The engine
                            honors an ordinal (it builds torch.device(device)
                            and keeps .index), so 'cuda:1' addresses the second
                            GPU.  'auto' is the engine's own choice: CUDA when
                            available, else CPU.  An unavailable device is a
                            startup error, never a silent fallback -- unlike
                            LuxTTS, this engine does not resolve one itself.
    VELVETVOICE_BUNDLE      Model bundle: 'small' (18M) or 'mini' (7M).
                            Default: small
    VELVETVOICE_CODEC       Output codec: '48k' (LavaSR-enhanced, 48000 Hz) or
                            '24k' (native, 24000 Hz and slightly faster).
                            Default: 48k
    VELVETVOICE_FLOW_GAIN   Conditioning gain baked into the flow network;
                            the engine's README suggests 0.8-1.2.
                            Default: 1.1
    VELVETVOICE_CACHE_DIR   Where the engine caches its HuggingFace download.
                            Relative paths resolve against the server's working
                            directory.  Default: velvet_models
    VELVETVOICE_HOST        Bind host for `python server_velvetVoice.py`.
                            Default: 0.0.0.0
    VELVETVOICE_PORT        Bind port for `python server_velvetVoice.py`.
                            Default: 7500

Install the engine.  VelvetVoice is not on PyPI, so it comes from git:

    pip install git+https://github.com/ysharma3501/VelvetVoice.git

Extra dependencies beyond the VelvetVoice package:

    pip install fastapi uvicorn loguru soundfile
    pip install ./tts-engine-common   # in-repo copy; or: pip install -e ./tts-engine-common

Or use the uv environment in envs/velvetvoice/ (python3 tools/serve.py velvetvoice).

Usage:
    python server_velvetVoice.py
    # or: uvicorn server_velvetVoice:app --host 0.0.0.0 --port 7500
"""

from __future__ import annotations

import base64
import io
import math
import os
import random
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal

import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from velvet_tts import VelvetVoice

from tts_engine_common import (
    DEFAULT_LANGUAGE,
    CoreHealthResponse,
    CoreSynthesisResponse,
    MAX_AUDIO_B64_CHARS,
    RELEASE_VERSION,
    add_validation_error_handler,
    build_capabilities,
    capabilities_endpoint,
    cleanup_temp,
    compute_rtf,
    decode_base64,
    new_request_id,
    normalize_language,
    numpy_to_wav_bytes,
    parse_device,
    require_cuda_available,
    temp_audio_dir,
    validate_language_code,
    write_temp_audio,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# The engine builds torch.device(device) and keeps its .index, so an ordinal
# really does address a second GPU (velvet_tts/engine.py); 'auto' is the
# engine's own "CUDA if there is one, else CPU".  MPS and XPU are not: the
# engine rejects any device whose type is not cpu or cuda.
DEVICE_ENV = "VELVETVOICE_DEVICE"
DEVICE_SETTING = os.getenv(DEVICE_ENV, "cuda")
DEVICE_FAMILIES = ("auto", "cpu", "cuda")
DEVICE_ALLOW_INDEX = True
DEVICE_SPEC = parse_device(
    DEVICE_SETTING,
    env_var=DEVICE_ENV,
    families=DEVICE_FAMILIES,
    allow_index=DEVICE_ALLOW_INDEX,
)
# The stripped, grammar-checked string -- what the engine receives and what
# /health and /capabilities report.  Never the raw environment value.
DEVICE = DEVICE_SPEC.requested

BUNDLE = os.getenv("VELVETVOICE_BUNDLE", "small")
CODEC = os.getenv("VELVETVOICE_CODEC", "48k")
FLOW_GAIN = float(os.getenv("VELVETVOICE_FLOW_GAIN", "1.1"))
CACHE_DIR = os.getenv("VELVETVOICE_CACHE_DIR", "velvet_models")

# The engine's own vocabulary for the two knobs above (VelvetVoice.__init__
# and load_model); copied here so a typo fails at startup, not after a
# several-hundred-megabyte download.
BUNDLES = ("small", "mini")
CODECS = ("48k", "24k")


def _validate_config() -> None:
    """Fail fast on bad configuration instead of partway through a download."""
    if BUNDLE not in BUNDLES:
        raise ValueError(f"VELVETVOICE_BUNDLE must be one of {BUNDLES}, got {BUNDLE!r}")
    if CODEC not in CODECS:
        raise ValueError(f"VELVETVOICE_CODEC must be one of {CODECS}, got {CODEC!r}")
    if not math.isfinite(FLOW_GAIN) or FLOW_GAIN <= 0:
        raise ValueError(f"VELVETVOICE_FLOW_GAIN must be finite and positive, got {FLOW_GAIN}")
    if not CACHE_DIR.strip():
        raise ValueError("VELVETVOICE_CACHE_DIR must not be empty")


_validate_config()

MODEL_LABEL = f"YatharthS/VelvetVoice-{BUNDLE}"

# The engine's sample_rate property: 48000 for the LavaSR-enhanced codec, the
# model's native 24000 otherwise.  Confirmed against the engine, not assumed.
SAMPLE_RATE = 48000 if CODEC == "48k" else 24000

# The voice used when a request names neither a clip nor a preset: the engine's
# own default, and the one voice export_bundle() refuses to ship without.
DEFAULT_VOICE = "alba"

SEED_MIN = 1
SEED_MAX = 1000

# The engine README's explicit lower bound for a usable clone.
MIN_PROMPT_DURATION_S = 3.0

# Upper bound, measured rather than guessed.  The engine encodes a reference
# into a 512 slot KV cache at roughly 12.6 slots per second and refuses a
# voice whose prefix plus 8 would overflow it (velvet_tts/engine.py), which
# puts the ceiling between 40 s (502 slots, accepted) and 41 s (rejected).
# Advertised and enforced here for the same reason KittenTTS's window is: a
# limit the client can see is a limit the client can plan around.
MAX_PROMPT_DURATION_S = 40.0

# Sanity valve for the request payload: the fleet's MAX_AUDIO_B64_CHARS (10M
# base64 chars) decodes to ~7.5 MB, which is ~78 s of 48 kHz 16-bit mono
# (96 kB/s).  A 24 kHz server holds roughly twice that many seconds, and the
# MAX_PROMPT_DURATION_S gate above is the real limit on clip length either way.
MAX_AUDIO_B64_LEN = MAX_AUDIO_B64_CHARS

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class SynthesisRequest(BaseModel):
    """A single synthesis request. Unknown fields are rejected (422)."""

    model_config = ConfigDict(extra="forbid")

    # --- core vocabulary (tts_engine_common.CORE_FIELDS) -------------------
    text: str = Field(
        ...,
        min_length=1,
        description=(
            "Text to synthesize, e.g. 'Hello there'.  Long inputs are fine: "
            "the engine splits the text into sentences and generates them in "
            "batches.  One caveat -- the text and a reference clip share the "
            "engine's KV budget, so a long clip leaves less room here; an "
            "over-budget pair is a 400, not a 500."
        ),
    )
    audio_base64: str | None = Field(
        None,
        min_length=1,
        max_length=MAX_AUDIO_B64_LEN,
        description=(
            "Reference voice sample (3-40 s of a single speaker; 10 s clones "
            "well) as a base64 string, cloned zero-shot.  The engine reads "
            "references with scipy.io.wavfile, so this must be **WAV** -- an "
            "MP3/OGG/FLAC upload is a 400.  Omit to use `voice` or the "
            "bundle's default voice.  Mutually exclusive with `voice`."
        ),
    )
    language: str | None = Field(
        DEFAULT_LANGUAGE,
        description=(
            "Two-letter language code, e.g. 'en'.  Accepted for API "
            "consistency but not forwarded: the engine has no language "
            "parameter (its checkpoint is English).  Omitted or empty "
            "defaults to 'en'."
        ),
    )
    seed: int | None = Field(
        None,
        ge=SEED_MIN,
        le=SEED_MAX,
        description=(
            "Random seed for reproducibility.  If omitted, a random seed in "
            f"[{SEED_MIN}, {SEED_MAX}] is chosen and echoed in the response.  "
            "The engine seeds its own sampler from this, so the same seed, "
            "text and voice give identical audio."
        ),
    )

    # --- engine-specific ---------------------------------------------------
    voice: str | None = Field(
        None,
        description=(
            "Preset voice name from the loaded bundle (both bundles ship the "
            "same set, e.g. 'alba', 'anna', 'eve', 'vera').  The list is not "
            "advertised in this document because it belongs to the downloaded "
            "bundle, not to the server; an unknown name is a 400 that lists "
            "what the bundle does offer.  Omit (together with `audio_base64`) "
            "to use the default voice.  Mutually exclusive with `audio_base64`."
        ),
    )

    @field_validator("text")
    @classmethod
    def _validate_text(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must contain non-whitespace characters")
        return v

    @field_validator("language", mode="before")
    @classmethod
    def _normalize_language(cls, v: object) -> str:
        # docs/02: null/empty means English.  'mode=before' means ``v`` is
        # the raw JSON value (pre-coercion): non-strings are rejected here
        # as ValueError (422), never downstream as AttributeError (500).
        return normalize_language(v)

    @field_validator("language")
    @classmethod
    def _check_language(cls, v: str) -> str:
        # Not forwarded to the engine, but a malformed code like 'x?' is
        # still a client error, and 'auto' is not offered: the engine has no
        # language detection to sentinel for.
        return validate_language_code(v)

    @model_validator(mode="after")
    def _voice_source_exclusive(self) -> "SynthesisRequest":
        # The engine takes exactly one voice source per request
        # (use_voice(source)), so both together is ambiguous rather than
        # additive: reject instead of silently picking one.
        if self.audio_base64 is not None and self.voice is not None:
            raise ValueError("audio_base64 and voice are mutually exclusive; send one")
        return self


class SynthesisResponse(CoreSynthesisResponse):
    """The synthesis result (core fields from tts_engine_common, plus fid)."""

    fid: str = Field(
        ...,
        description="Per-request id; prefixes this request's server log "
        "lines and closes the detail of any 500 it raises.",
    )


class HealthResponse(CoreHealthResponse):
    """The /health core from tts_engine_common, with this engine's serverType.

    model/device pick up the import-time config; version carries the shared
    RELEASE_VERSION constant — overriding it (or hand-rolling this model) is
    how a server drifts from every other server in the repo.
    """

    serverType: Literal["VelvetVoice"] = "VelvetVoice"
    model: str = MODEL_LABEL
    device: str = DEVICE


# ---------------------------------------------------------------------------
# Capabilities (derived from SynthesisRequest — single source of truth)
# ---------------------------------------------------------------------------

CAPABILITIES = build_capabilities(
    SynthesisRequest,
    engine="velvet-voice",
    model=MODEL_LABEL,
    device=DEVICE,
    sample_rate=SAMPLE_RATE,
    watermarked=False,
    endpoint="/synthesize",
    reference_audio={
        "required": False,
        "formats": ["wav"],
        "min_duration_s": MIN_PROMPT_DURATION_S,
        "max_duration_s": MAX_PROMPT_DURATION_S,
        "note": (
            "Optional: omit to use a `voice` preset or the bundle's default "
            "voice.  The engine reads references with scipy.io.wavfile, so "
            "the container must be WAV.  3-40 s: the floor is the engine "
            "README's, the ceiling is its 512 slot KV budget (measured).  "
            "That budget is shared with the generated text, so a clip near "
            "the ceiling only supports short text.  No transcript is needed "
            "— there is no `reference_text` field."
        ),
    },
    # docs/02 no-support case (the LuxTTS/Pocket TTS precedent): the engine
    # has no language parameter at all, so the code is accepted but never
    # forwarded and there is nothing honest to advertise.  Which checkpoint
    # is loaded shows up in the `model` label instead.
    languages=None,
)

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Pre-load the model on startup and free it on shutdown."""
    _get_runtime()
    yield
    global _runtime
    if _runtime is not None:
        del _runtime.engine
        _runtime = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("Model unloaded and CUDA cache cleared.")


app = FastAPI(
    title="VelvetVoice API",
    description=(
        "REST API around VelvetVoice, a lightweight one-step flow-matching "
        "engine.  Send text with a reference clip, a preset voice name, or "
        "neither, and get back speech.  Synthesis requests are serialized "
        "(single shared model).  Machine-readable parameter metadata at "
        "GET /capabilities."
    ),
    version=RELEASE_VERSION,
    lifespan=lifespan,
)

app.add_api_route(
    "/capabilities",
    capabilities_endpoint(CAPABILITIES),
    methods=["GET"],
    tags=["System"],
    summary="Machine-readable description of the request parameters",
)

# FastAPI's default 422 echoes the rejected body back -- on a voice-cloning
# server that body is someone's reference recording (issue #78).
add_validation_error_handler(app)

# ---------------------------------------------------------------------------
# Runtime — thin wrapper around the VelvetVoice engine
# ---------------------------------------------------------------------------


@dataclass
class VelvetVoiceRuntime:
    """Holds the loaded engine and its metadata for the lifetime of the server."""

    engine: VelvetVoice
    sample_rate: int
    device: str
    # The bundle's preset voice names, or None when the engine could not be
    # asked (see _preset_voices).
    voices: frozenset[str] | None


_runtime: VelvetVoiceRuntime | None = None

# use_voice() replaces the engine's conditioned voice and *discards* its
# CUDA-graph/KV runtimes; generate() reads both.  Two overlapping requests
# would therefore switch each other's voice mid-generation, so the pair is
# one critical section.  (The engine serializes each call internally with its
# own lock -- that is not the same thing as making the pair atomic.)
_synthesis_lock = threading.Lock()

_TEMP_AUDIO_DIR = temp_audio_dir("velvet_voice_rest_api")


def _check_device_available() -> None:
    """Refuse a device this box cannot serve, before any checkpoint is read."""
    require_cuda_available(
        DEVICE_SPEC,
        env_var=DEVICE_ENV,
        is_available=torch.cuda.is_available,
        device_count=torch.cuda.device_count,
    )


def _preset_voices(engine: VelvetVoice) -> frozenset[str] | None:
    """The loaded bundle's preset voice names, or None when they are unknown.

    The names live inside the downloaded bundle file, not in the installed
    package (the engine excludes its own ``information/`` directory from the
    wheel), so there is no import-time list to advertise and none to hard-code
    -- a copied list would be a list that can drift.  The bundle is readable
    through a private attribute because the engine publishes no accessor; when
    that ever changes the answer is None, and validation is simply skipped
    rather than guessed at.
    """
    bundle = getattr(engine.tts, "_bundle_data", None)
    voices = None if bundle is None else bundle.get("voices")
    if not voices:
        return None
    return frozenset(voices)


def _get_runtime() -> VelvetVoiceRuntime:
    """Return the global runtime, loading the engine once on first call."""
    global _runtime
    if _runtime is None:
        # Before a single byte of checkpoint is read: an unavailable device is
        # a startup error, and this engine does not fall back on its own.
        _check_device_available()
        logger.info(
            "Loading {} (bundle={}, codec={}, flow_gain={}, device={}; first "
            "run downloads from HuggingFace into {}) ...",
            MODEL_LABEL,
            BUNDLE,
            CODEC,
            FLOW_GAIN,
            DEVICE,
            CACHE_DIR,
        )
        engine = VelvetVoice(
            load_mode="tts",
            bundle=BUNDLE,
            codec=CODEC,
            device=DEVICE,
            flow_gain=FLOW_GAIN,
            cache_dir=CACHE_DIR,
        )
        _runtime = VelvetVoiceRuntime(
            engine=engine,
            sample_rate=engine.tts.sample_rate,
            device=str(engine.tts.device),
            voices=_preset_voices(engine),
        )
        logger.info(
            "Model loaded: {} Hz, device {}, {} preset voices.",
            _runtime.sample_rate,
            _runtime.device,
            "unknown" if _runtime.voices is None else len(_runtime.voices),
        )
    return _runtime


# ---------------------------------------------------------------------------
# Global exception handler — catches anything that slips past endpoint handlers
# ---------------------------------------------------------------------------


@app.exception_handler(Exception)
async def _unhandled_exception(_request, exc: Exception) -> JSONResponse:
    """Return a meaningful 500 instead of FastAPI's blank ``detail: ''``."""
    logger.error("Unhandled exception: {}", exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {exc}"},
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse, tags=["System"])
def root() -> str:
    """A friendly landing page so browser visitors don't get the auto-generated docs."""
    return f"""
    <!DOCTYPE html>
    <html>
    <head><title>VelvetVoice REST API</title></head>
    <body>
        <h1>VelvetVoice REST API</h1>
        <p>Model: <code>{MODEL_LABEL}</code> on <code>{DEVICE}</code>.
        This server is a REST API, not a web server.</p>
        <p>Use a REST client like <strong>Postman</strong>, <strong>Insomnia</strong>,
        or <strong>curl</strong> to make requests (interactive docs at <a href="/docs">/docs</a>).</p>
        <ul>
            <li><code>GET /capabilities</code> &mdash; Machine-readable parameter metadata</li>
            <li><code>GET /health</code> &mdash; Check server status</li>
            <li><code>POST /synthesize</code> &mdash; Generate speech</li>
        </ul>
    </body>
    </html>
    """


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    """Check whether the server is alive and the model is loaded."""
    if _runtime is None:
        logger.warning("Health check: model not yet loaded.")
    return HealthResponse()


@app.post(
    "/synthesize",
    response_model=SynthesisResponse,
    tags=["Synthesis"],
    summary="Synthesize speech from text + reference audio or preset voice",
)
def synthesize(req: SynthesisRequest) -> SynthesisResponse:
    """
    Synthesize audio using the provided text plus a reference clip, a preset
    voice, or neither (the bundle's default voice).

    The full parameter list is documented at GET /capabilities; the request
    schema mirrors it exactly (same model, no drift).
    """
    # Minted at entry, not at response time (issue #82): every log line this
    # request writes is labelled with it, and a 500 can name it.
    fid = new_request_id()

    runtime = _get_runtime()

    seed = req.seed if req.seed is not None else random.randint(SEED_MIN, SEED_MAX)

    # Resolve the voice source before any work: a clip is staged to a temp
    # file the engine can read, a preset name is handed over as-is, and
    # silence means the bundle default.  `staged` tracks the one case that
    # owns a file, so cleanup can never delete a path it did not write.
    staged: str | None = None
    if req.voice is not None:
        if runtime.voices is not None and req.voice not in runtime.voices:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unknown voice {req.voice!r}; the bundle offers "
                    f"{len(runtime.voices)} voices (e.g. "
                    f"{sorted(runtime.voices)[:5]})."
                ),
            )
        source = req.voice
        source_label = f"preset:{req.voice}"
    elif req.audio_base64 is not None:
        try:
            raw_audio = decode_base64(req.audio_base64)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 audio: {exc}")
        _check_reference_audio(raw_audio)
        # The engine wants a file path for a reference and caches nothing by
        # it, so this is a one-shot UUID temp file, deleted on the way out.
        staged = write_temp_audio(raw_audio, _TEMP_AUDIO_DIR)
        source = staged
        source_label = "reference clip"
    else:
        source = DEFAULT_VOICE
        source_label = f"default:{DEFAULT_VOICE}"

    logger.info(
        "[{}] Synthesizing: seed={}, text_len={}, voice={}, lang={} (not forwarded)",
        fid,
        seed,
        len(req.text),
        source_label,
        req.language,
    )

    try:
        t0 = time.perf_counter()

        with _synthesis_lock:
            # The engine signals every input problem it can see -- a clip past
            # its KV budget, a non-WAV container, non-finite samples, a text
            # that leaves no room to generate -- as ValueError.  Those are 400s
            # a client can act on; anything else stays a 500 below.
            try:
                runtime.engine.tts.use_voice(source)
            except ValueError as exc:
                logger.warning("[{}] Engine refused the voice: {}", fid, exc)
                raise HTTPException(
                    status_code=400, detail=f"Reference audio was rejected: {exc}"
                ) from exc
            try:
                result = runtime.engine.tts.generate([req.text], seed=seed)
            except ValueError as exc:
                # Almost always the shared KV budget: the reference prefix and
                # the text chunk plus its generation have to fit in 512 slots
                # together, so a long clip is what makes an ordinary request
                # overflow.  The engine's own advice ("increase capacity") is
                # not something a REST client can do, so say what it can.
                logger.warning("[{}] Engine refused the text: {}", fid, exc)
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"The engine rejected this text and reference "
                        f"combination: {exc}  A reference clip and the text "
                        "share the engine's KV budget and this server does "
                        "not expose its capacity, so shorten one or the "
                        "other."
                    ),
                ) from exc

        time_used = time.perf_counter() - t0

        # GenerationResult.waveforms are unpadded CPU float32 tensors.
        waveform = result.waveforms[0]
        sample_rate = result.sample_rate
        audio_array = waveform.detach().cpu().numpy().reshape(-1)

        rtf = compute_rtf(time_used, len(audio_array), sample_rate)
        audio_b64 = base64.b64encode(
            numpy_to_wav_bytes(audio_array, sample_rate)
        ).decode("ascii")

        logger.info(
            "[{}] Synthesis complete: {:.1f} s wall-clock, {:.1f} s audio, RTF={}",
            fid,
            time_used,
            len(audio_array) / sample_rate if sample_rate else 0.0,
            f"{rtf:.3f}" if rtf is not None else "n/a",
        )

        return SynthesisResponse(
            audio_base64=audio_b64,
            sample_rate=sample_rate,
            seed=seed,
            fid=fid,
            time_used=time_used,
            rtf=rtf,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("[{}] Synthesis failed: {}", fid, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"{exc} [fid {fid}]")
    finally:
        # Only the staged clip owns a file; a preset name and the default do
        # not, and cleanup_temp() swallows its own failures.
        if staged is not None:
            cleanup_temp(staged)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _check_reference_audio(raw_bytes: bytes) -> None:
    """Reject a reference clip that is not a WAV, or is outside the window.

    The container check is the one that surprises people: every other
    tts-serve engine sniffs its reference through soundfile/librosa and takes
    MP3, OGG and FLAC, but this engine hands the path straight to
    ``scipy.io.wavfile.read`` (velvet_tts/_audio.py), which decodes nothing
    else.  Catching it here turns an opaque decode error into an instruction.
    """
    if raw_bytes[:4] != b"RIFF" or raw_bytes[8:12] != b"WAVE":
        raise HTTPException(
            status_code=400,
            detail=(
                "Reference audio must be a WAV file: the engine reads "
                "references with scipy.io.wavfile, which cannot decode "
                "MP3/OGG/FLAC.  Re-encode the clip and try again."
            ),
        )
    try:
        info = sf.info(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Could not decode reference audio: {exc}"
        )
    duration = info.frames / info.samplerate if info.samplerate else 0.0
    if duration < MIN_PROMPT_DURATION_S:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Reference audio is {duration:.2f} s long; at least "
                f"{MIN_PROMPT_DURATION_S:.0f} s is required for usable "
                "voice cloning."
            ),
        )
    if duration > MAX_PROMPT_DURATION_S:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Reference audio is {duration:.2f} s long; at most "
                f"{MAX_PROMPT_DURATION_S:.0f} s fits the engine's KV budget "
                "for a reference.  Trim the clip."
            ),
        )


# ---------------------------------------------------------------------------
# Main (for running directly: python server_velvetVoice.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    host = os.getenv("VELVETVOICE_HOST", "0.0.0.0")
    port = int(os.getenv("VELVETVOICE_PORT", "7500"))
    logger.info("Starting VelvetVoice REST API server on {}:{}", host, port)
    # Pass the app object directly instead of a module path string,
    # so this works regardless of how the file is invoked.
    uvicorn.run(app, host=host, port=port, log_level="info")