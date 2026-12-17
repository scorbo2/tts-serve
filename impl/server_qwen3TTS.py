"""
FastAPI REST server for Qwen3-TTS voice cloning.

Loads the model once on startup, then exposes a single POST endpoint for
synthesis.  Clients send text plus a reference audio sample (base64); the
transcript of that sample is optional (when omitted, the engine falls back
to speaker-embedding-only cloning, which may reduce quality).  The server
returns the generated audio as base64-encoded 24 kHz WAV.

Capabilities: GET /capabilities returns a machine-readable description of
every request parameter, derived from the Pydantic request model so it can
never drift from what the server actually validates (see the
tts-engine-common README).

Model weights are downloaded from HuggingFace on first start unless a local
path is given.  The language list below is the Base checkpoint's (10
languages + auto); the engine itself validates against its own config.

Configuration (environment variables):
    QWEN3TTS_MODEL      HuggingFace id or local path.
                        Default: Qwen/Qwen3-TTS-12Hz-1.7B-Base
    QWEN3TTS_DEVICE     Device to load the model on: 'cuda', 'cuda:<index>',
                        'mps', or 'cpu'.  Default: cuda.  The shared grammar
                        (docs/01 D8) is checked at import time; a CUDA request
                        this box cannot serve (no CUDA at all, or an index past
                        the last GPU) fails before the checkpoint is loaded.
    QWEN3TTS_HOST       Bind host for `python server_qwen3TTS.py`.
                        Default: 0.0.0.0
    QWEN3TTS_PORT       Bind port for `python server_qwen3TTS.py`.
                        Default: 7500

Extra dependencies beyond the qwen-tts package:
    pip install fastapi uvicorn loguru soundfile
    pip install ../tts-engine-common # in-repo copy; or: pip install -e ../tts-engine-common

Usage:
    python server_qwen3TTS.py
    # or: uvicorn server_qwen3TTS:app --host 0.0.0.0 --port 7500
"""

from __future__ import annotations

import base64
import io
import os
import random
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, field_validator
from qwen_tts import Qwen3TTSModel
from tts_engine_common import (
    DEFAULT_LANGUAGE,
    CoreHealthResponse,
    MAX_AUDIO_B64_CHARS,
    RELEASE_VERSION,
    CoreSynthesisResponse,
    add_validation_error_handler,
    build_capabilities,
    capabilities_endpoint,
    canonical_language_codes,
    canonical_language_literal,
    compute_rtf,
    decode_base64,
    new_request_id,
    normalize_language,
    numpy_to_wav_bytes,
    parse_device,
    parse_int_setting,
    require_cuda_available,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_NAME_OR_PATH = os.getenv("QWEN3TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
DEVICE_ENV = "QWEN3TTS_DEVICE"
DEVICE_SETTING = os.getenv(DEVICE_ENV, "cuda")

# What this engine can serve.  The device lands on transformers'
# `device_map=`, whose documented grammar includes an indexed CUDA device, so
# a second GPU is addressable here (it was not under the old membership tuple,
# which made this server strictly less capable than its Ming/Ming-MoE
# siblings).  Grammar rules are shared (docs/01 D8).
DEVICE_FAMILIES = ("cuda", "mps", "cpu")
DEVICE_ALLOW_INDEX = True
DEVICE_SPEC = parse_device(DEVICE_SETTING, env_var=DEVICE_ENV, families=DEVICE_FAMILIES)
# The canonical device string is what the grammar validated, not the raw env
# value: parse_device strips surrounding whitespace, and everything downstream
# (device_map=, /health, /capabilities) must see exactly what was accepted.
DEVICE = DEVICE_SPEC.requested


def _check_device_available() -> None:
    """Raise unless this box can serve the configured CUDA request.

    Without it, `device_map='cuda:9'` reaches the loader, which downloads the
    checkpoint and only then fails while placing weights -- the failure this
    server promises to catch first (docs/01 D8).
    """
    require_cuda_available(
        DEVICE_SPEC,
        is_available=torch.cuda.is_available,
        device_count=torch.cuda.device_count,
        env_var=DEVICE_ENV,
    )

# The speech tokenizer emits 24 kHz audio; generate_voice_clone() echoes the
# rate back in its return value, which is what every response uses.
SAMPLE_RATE = 24000

SEED_MIN = 1
SEED_MAX = 1000

# Heuristic lower bound: below this the speaker embedding / reference codes
# degrade to near-garbage (the README's "3-second rapid voice clone" is the
# sweet spot).
MIN_REF_DURATION_S = 2.0

# Sanity valve for the request payload: the fleet's MAX_AUDIO_B64_CHARS (10M
# base64 chars) decodes to ~7.5 MB, which is ~156 s of 24 kHz 16-bit mono (48
# kB/s).
MAX_AUDIO_B64_LEN = MAX_AUDIO_B64_CHARS

# Base checkpoint language support (the engine lower-cases and validates
# against its own config at generate time, so this table is a UI/validation
# convenience, not the final arbiter).
#
# The API contract is two-letter codes (docs/02-language-handling.md); the
# engine wants lowercase *names*, so LANGUAGE_CODE_TO_NAME is this server's
# internal mapping table and everything else is derived from it.
LANGUAGE_CODE_TO_NAME = {
    "zh": "chinese",
    "en": "english",
    "fr": "french",
    "de": "german",
    "it": "italian",
    "ja": "japanese",
    "ko": "korean",
    "pt": "portuguese",
    "ru": "russian",
    "es": "spanish",
}
LANGUAGE_CODES = tuple(LANGUAGE_CODE_TO_NAME)

# The device grammar above (parse_device) is this server's whole import-time
# config check: a malformed QWEN3TTS_DEVICE already raised a ValueError naming
# the variable before this module finished importing.

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

# Dynamic Literal over the Base checkpoint's language codes (+ the engine's
# 'auto' auto-detection sentinel) so the request schema and the
# /capabilities enum share one source.  Built via the shared helper to pin
# canonical order ('auto' first, then sorted codes — not the mapping's
# declaration order); see tts_engine_common.canonical_language_literal for
# the pydantic Literal-cache collision that makes that pinning mandatory.
Language = canonical_language_literal(LANGUAGE_CODES, auto=True)


class SynthesisRequest(BaseModel):
    """A single synthesis request. Unknown fields are rejected (422)."""

    model_config = ConfigDict(extra="forbid")

    # --- core vocabulary (tts_engine_common.CORE_FIELDS) -------------------
    text: str = Field(
        ...,
        min_length=1,
        description="Text to synthesize, e.g. 'Hello there'.",
    )
    audio_base64: str = Field(
        ...,
        min_length=1,
        max_length=MAX_AUDIO_B64_LEN,
        description=(
            "Reference voice sample as a base64 string.  Any container "
            "soundfile can decode (WAV, MP3, OGG, FLAC, ...).  ~3 s is enough "
            "for high-quality cloning."
        ),
    )
    reference_text: str | None = Field(
        None,
        description=(
            "Exact transcript of the reference audio.  If omitted, "
            "x_vector_only_mode is enabled automatically (speaker-embedding-"
            "only cloning; quality may be reduced)."
        ),
    )
    language: Language | None = Field(
        DEFAULT_LANGUAGE,
        description=(
            "Two-letter language code, e.g. 'en', 'zh', or 'auto' for "
            f"auto-detection (supported: {', '.join(sorted(LANGUAGE_CODES))}).  "
            "Omitted or empty defaults to 'en'."
        ),
    )
    seed: int | None = Field(
        None,
        ge=SEED_MIN,
        le=SEED_MAX,
        description=(
            "Random seed for reproducibility.  If omitted, a random seed "
            f"in [{SEED_MIN}, {SEED_MAX}] is chosen and echoed in the response."
        ),
    )

    # --- engine-specific tuning (None = engine default) ---------------------
    x_vector_only_mode: bool = Field(
        False,
        description=(
            "Use only the speaker embedding (no reference transcript / "
            "in-context codes).  Cloning quality may be reduced."
        ),
    )
    temperature: float | None = Field(
        None,
        gt=0.0,
        le=2.0,
        description=(
            "Sampling temperature.  Omit for the engine default.  Must be "
            "positive when given: the engine hands it to Hugging Face "
            "TemperatureLogitsWarper, which rejects 0 outright (500)."
        ),
    )
    top_p: float | None = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Nucleus sampling threshold.  Omit for the engine default.",
    )
    repetition_penalty: float | None = Field(
        None,
        ge=1.0,
        le=2.0,
        description="Penalty applied to repeated tokens.  Omit for the engine default.",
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
        # Runs before the Literal check so the normalized default ('en') is
        # always a valid member.
        return normalize_language(v)


class SynthesisResponse(CoreSynthesisResponse):
    """The synthesis result (core fields from tts_engine_common, plus fid)."""

    fid: str = Field(
        ...,
        description="Per-request id; prefixes this request's server log lines "
        "and closes the detail of any error it causes.",
    )


class HealthResponse(CoreHealthResponse):
    """The /health core from tts_engine_common, with this engine's serverType.

    model/device pick up the import-time config; version carries the shared
    RELEASE_VERSION constant — overriding it here is how a server drifts.
    """

    serverType: Literal["Qwen3-TTS"] = "Qwen3-TTS"
    model: str = MODEL_NAME_OR_PATH
    device: str = DEVICE


# ---------------------------------------------------------------------------
# Capabilities (derived from SynthesisRequest — single source of truth)
# ---------------------------------------------------------------------------

CAPABILITIES = build_capabilities(
    SynthesisRequest,
    engine="qwen3-tts",
    model=MODEL_NAME_OR_PATH,
    device=DEVICE,
    sample_rate=SAMPLE_RATE,
    watermarked=False,
    endpoint="/synthesize",
    reference_audio={
        "required": True,
        "formats": ["wav", "mp3", "ogg", "flac"],
        "min_duration_s": MIN_REF_DURATION_S,
        "note": (
            "~3 s is enough for high-quality cloning.  If reference_text is "
            "omitted, cloning falls back to speaker-embedding-only mode."
        ),
    },
    languages=list(canonical_language_codes(LANGUAGE_CODES)),
    overrides={
        "x_vector_only_mode": {"advanced": True},
        "temperature": {"step": 0.05},
        "top_p": {"step": 0.01, "advanced": True},
        "repetition_penalty": {"step": 0.05, "advanced": True},
    },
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
        del _runtime.model
        _runtime = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("Model unloaded and CUDA cache cleared.")


app = FastAPI(
    title="Qwen3-TTS Voice Cloning API",
    description=(
        "REST API around Qwen3-TTS.  Send text + a reference audio sample and "
        "get back cloned speech.  Machine-readable parameter metadata at "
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
# Runtime — thin wrapper around the Qwen3-TTS model
# ---------------------------------------------------------------------------


@dataclass
class Qwen3TTSRuntime:
    """Holds the loaded model and its metadata for the lifetime of the server."""

    model: Qwen3TTSModel
    device: str


_runtime: Qwen3TTSRuntime | None = None


def _get_runtime() -> Qwen3TTSRuntime:
    """Return the global runtime, loading the model once on first call.

    The model is loaded in bfloat16 with Flash Attention 2 for best
    performance; if Flash Attention 2 is unavailable, it falls back to the
    default attention implementation.
    """
    global _runtime
    if _runtime is None:
        _check_device_available()
        logger.info(
            "Loading Qwen3-TTS model '%s' on device '%s' ...",
            MODEL_NAME_OR_PATH,
            DEVICE,
        )
        try:
            model = Qwen3TTSModel.from_pretrained(
                MODEL_NAME_OR_PATH,
                device_map=DEVICE,
                dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
            )
        except Exception:
            logger.warning(
                "Flash Attention 2 unavailable; falling back to default attention."
            )
            model = Qwen3TTSModel.from_pretrained(
                MODEL_NAME_OR_PATH,
                device_map=DEVICE,
                dtype=torch.bfloat16,
            )
        _runtime = Qwen3TTSRuntime(model=model, device=DEVICE)
        logger.info("Model loaded successfully.")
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
    <head><title>Qwen3-TTS REST API</title></head>
    <body>
        <h1>Qwen3-TTS Voice Cloning REST API</h1>
        <p>Model: <code>{MODEL_NAME_OR_PATH}</code> on <code>{DEVICE}</code>.
        This server is a REST API, not a web server.</p>
        <p>Use a REST client like <strong>Postman</strong>, <strong>Insomnia</strong>,
        or <strong>curl</strong> to make requests (interactive docs at <a href="/docs">/docs</a>).</p>
        <ul>
            <li><code>GET /capabilities</code> &mdash; Machine-readable parameter metadata</li>
            <li><code>GET /health</code> &mdash; Check server status</li>
            <li><code>POST /synthesize</code> &mdash; Generate cloned speech</li>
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
    summary="Synthesize speech from text + reference audio",
)
def synthesize(req: SynthesisRequest) -> SynthesisResponse:
    """
    Synthesize audio using the provided text and reference audio sample.

    The Qwen3-TTS Base model performs zero-shot voice cloning: it takes a
    short reference audio clip (and optionally its transcript), then
    generates new speech in the same voice.

    The full parameter list is documented at GET /capabilities; the request
    schema mirrors it exactly (same model, no drift).
    """
    # Minted at entry, not at response time (issue #82): every log line this
    # request writes is labelled with it, and a 500 can name it.
    fid = new_request_id()

    runtime = _get_runtime()

    # Resolve randomised seed for reproducibility.
    seed = req.seed if req.seed is not None else random.randint(SEED_MIN, SEED_MAX)

    # Omitting the transcript is not an error: the engine's ICL mode requires
    # it, so we transparently switch to speaker-embedding-only cloning.
    x_vector_only = req.x_vector_only_mode or req.reference_text is None

    # docs/02: the API speaks two-letter codes; the engine wants lowercase
    # names.  'auto' passes through (the engine's own auto-detection mode).
    engine_language = LANGUAGE_CODE_TO_NAME.get(req.language, req.language)

    logger.info(
        "[{}] Synthesizing: seed={}, text_len={}, lang={} (engine: {}), x_vector_only={}",
        fid,
        seed,
        len(req.text),
        req.language,
        engine_language,
        x_vector_only,
    )

    # Decode the reference audio in memory; the engine accepts
    # (np.ndarray, sr) tuples directly, so no temp file is needed (and the
    # engine's base64-string heuristic — which fails on b64 containing '/' —
    # is sidestepped entirely).
    try:
        raw_audio = decode_base64(req.audio_base64)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 audio: {exc}")

    _check_reference_audio(raw_audio)

    try:
        ref_wav, ref_sr = _decode_wav(raw_audio)
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Could not decode reference audio: {exc}"
        )

    # Only forward sampling params the client actually set, so the engine's
    # own defaults apply otherwise.
    sampling = {
        "temperature": req.temperature,
        "top_p": req.top_p,
        "repetition_penalty": req.repetition_penalty,
    }
    sampling = {k: v for k, v in sampling.items() if v is not None}

    try:
        t0 = time.perf_counter()

        torch.manual_seed(seed)
        wavs, sr = runtime.model.generate_voice_clone(
            text=req.text,
            language=engine_language,  # e.g. 'en' -> 'english'; 'auto' passes through
            ref_audio=(ref_wav, ref_sr),
            ref_text=req.reference_text,
            x_vector_only_mode=x_vector_only,
            **sampling,
        )

        time_used = time.perf_counter() - t0

        # wavs[0] is the generated waveform (1-D numpy array, float32).
        wav = wavs[0]

        rtf = compute_rtf(time_used, len(wav), sr)

        audio_bytes = numpy_to_wav_bytes(wav, sr)
        audio_b64 = base64.b64encode(audio_bytes).decode("ascii")

        audio_duration = len(wav) / sr if sr else 0.0
        logger.info(
            "[{}] Synthesis complete: {:.1f} s wall-clock, {:.1f} s audio, RTF={}",
            fid,
            time_used,
            audio_duration,
            f"{rtf:.3f}" if rtf is not None else "n/a",
        )

        return SynthesisResponse(
            audio_base64=audio_b64,
            sample_rate=sr,
            seed=seed,
            fid=fid,
            time_used=time_used,
            rtf=rtf,
        )

    except Exception as exc:
        logger.error("[{}] Synthesis failed: {}", fid, exc, exc_info=True)
        # The detail carries the id, so the client's report and the traceback
        # above (which it cannot see) are the same request.
        raise HTTPException(status_code=500, detail=f"{exc} [fid {fid}]")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _check_reference_audio(raw_bytes: bytes) -> None:
    """Header-only decode to reject undecodable or too-short reference clips."""
    try:
        info = sf.info(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Could not decode reference audio: {exc}"
        )
    duration = info.frames / info.samplerate if info.samplerate else 0.0
    if duration < MIN_REF_DURATION_S:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Reference audio is {duration:.2f} s long; at least "
                f"{MIN_REF_DURATION_S:.0f} s is required for usable voice cloning."
            ),
        )


def _decode_wav(raw_bytes: bytes) -> tuple[np.ndarray, int]:
    """Full decode to a mono 1-D float32 waveform plus its sample rate."""
    wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if wav.ndim > 1:  # multi-channel -> mono (the engine expects 1-D)
        wav = wav.mean(axis=1)
    return wav, sr


# ---------------------------------------------------------------------------
# Main (for running directly: python server_qwen3TTS.py)
# ---------------------------------------------------------------------------

# Read at import time like every other knob, not inside `__main__`: a bad
# port names itself (issue #100) instead of dying in bare int() after
# `import uvicorn` already failed for an unrelated reason.
PORT = parse_int_setting("QWEN3TTS_PORT", default="7500")

if __name__ == "__main__":
    import uvicorn

    host = os.getenv("QWEN3TTS_HOST", "0.0.0.0")
    logger.info("Starting Qwen3-TTS REST API server on %s:%d", host, PORT)
    # Pass the app object directly instead of a module path string,
    # so this works regardless of how the file is invoked.
    uvicorn.run(app, host=host, port=PORT, log_level="info")
