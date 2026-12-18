"""
FastAPI REST server for Chatterbox Multilingual voice cloning.

Loads the model once on startup, then exposes a single POST endpoint for
synthesis.  Clients send text plus a reference audio sample (base64); the
server returns the generated audio as base64-encoded 24 kHz WAV.  All output
is PerTh-watermarked by the library itself.

Unlike most tts-serve engines, Chatterbox conditions purely on the reference
audio -- there is no transcript-of-the-reference field in the request schema,
so the `reference_text` core field is deliberately absent from this server.

Capabilities: GET /capabilities returns a machine-readable description of
every request parameter, derived from the Pydantic request model so it can
never drift from what the server actually validates (see the
tts-engine-common README).

Model weights are downloaded from HuggingFace (ResembleAI/chatterbox) on
first start.  Set HF_TOKEN in the environment if your checkpoint needs it.

Configuration (environment variables):
    CHATTERBOX_DEVICE    Device to load the model on: 'cuda', 'mps', or 'cpu'.
                         Default: cuda.  'cuda:<index>' is deliberately NOT
                         accepted (unlike the Ming/Qwen/VoxCPM servers): the
                         engine's device handling is family-based, so an
                         indexed value risks a silent mismatch between the
                         subsystems rather than selecting GPU 1.  Pin a GPU
                         with CUDA_VISIBLE_DEVICES=1 instead.  The shared
                         grammar (docs/01 D8) is checked at import time;
                         whether the requested family exists is the engine
                         loader's own decision, which this server does not
                         pre-empt.
    CHATTERBOX_T3_MODEL  Multilingual T3 checkpoint.  One of: v2, v3
                         (aliases t3_mtl23ls_v2 / t3_mtl23ls_v3), or a custom
                         .safetensors filename.  Default: v3 (latest release).
    CHATTERBOX_HOST      Bind host for `python server_chatterbox.py`.
                         Default: 0.0.0.0
    CHATTERBOX_PORT      Bind port for `python server_chatterbox.py`.
                         Default: 7500

Install the engine (pinned git commit -- see note below):
    pip install "git+https://github.com/resemble-ai/chatterbox.git@5de7a54aa4e5e2baadb0182dde554908b48b85c2"
Or use the uv environment in envs/chatterbox/ (python3 tools/serve.py chatterbox).

Extra dependencies beyond the Chatterbox package:
    pip install fastapi uvicorn loguru soundfile
    pip install ../tts-engine-common # in-repo copy; or: pip install -e ../tts-engine-common

NOTE on installation: the latest PyPI release (chatterbox-tts 0.1.7)
predates the v3 multilingual API this server imports, and a git install is
indistinguishable from it via `pip show` (both report 0.1.7). Install from
the pinned commit above until upstream ships a newer release, then revert
to: pip install chatterbox-tts

Usage:
    python server_chatterbox.py
    # or: uvicorn server_chatterbox:app --host 0.0.0.0 --port 7500
"""

from __future__ import annotations

import base64
import io
import os
import random
import threading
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

# The latest PyPI release (chatterbox-tts 0.1.7) predates the v3 multilingual
# API imported below, and `pip show` cannot tell the two installs apart (both
# report 0.1.7). Pin the git commit instead. Keep in sync with the module
# docstring and impl/server_chatterbox.md.
_CHATTERBOX_INSTALL = (
    "git+https://github.com/resemble-ai/chatterbox.git"
    "@5de7a54aa4e5e2baadb0182dde554908b48b85c2"
)

# If importing fails because *one of these* is missing, the diagnosis is
# "missing or stale Chatterbox install" and the hint below applies. Any other
# missing name (e.g. 'torch') is a broken transitive dependency that a
# reinstall would not fix -- re-raise those untouched.
_CHATTERBOX_IMPORT_NAMES = (
    "chatterbox",
    "chatterbox.mtl_tts",
    "MULTILINGUAL_T3_MODELS",
    "S3GEN_SR",
    "SUPPORTED_LANGUAGES",
    "ChatterboxMultilingualTTS",
)

try:
    from chatterbox.mtl_tts import (
        MULTILINGUAL_T3_MODELS,
        S3GEN_SR,
        SUPPORTED_LANGUAGES,
        ChatterboxMultilingualTTS,
    )
except ImportError as exc:
    if getattr(exc, "name", None) not in _CHATTERBOX_IMPORT_NAMES:
        raise
    # The failed import *is* the version probe: the name exists only in
    # post-#516 builds, and the version string is useless (see above).
    raise ImportError(
        "This server needs the Chatterbox v3 multilingual API, which the "
        "PyPI release of chatterbox-tts (0.1.7) does not include -- and "
        "which `pip show` cannot detect (both installs report 0.1.7). "
        "Install the pinned git commit instead:\n"
        f'    pip install "{_CHATTERBOX_INSTALL}"'
    ) from exc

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
    cleanup_temp,
    compute_rtf,
    decode_base64,
    new_request_id,
    normalize_language,
    numpy_to_wav_bytes,
    parse_device,
    parse_int_setting,
    temp_audio_dir,
    write_temp_audio,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEVICE_ENV = "CHATTERBOX_DEVICE"
DEVICE_SETTING = os.getenv(DEVICE_ENV, "cuda")
T3_MODEL = os.getenv("CHATTERBOX_T3_MODEL", "v3")
MODEL_LABEL = f"chatterbox-multilingual-{T3_MODEL}"

# What this engine can serve; the grammar rules are shared (docs/01 D8) and
# this replaces the old membership tuple.
#
# No 'cuda:<index>': Chatterbox takes a device *family* and its loader keys its
# own decisions on that string, so an index here is not a documented input --
# the failure mode of an unverifiable value is a subsystem quietly landing
# somewhere else, which is worse than a refused start.  GPU selection is
# CUDA_VISIBLE_DEVICES' job for this engine.
DEVICE_FAMILIES = ("cuda", "mps", "cpu")
DEVICE_ALLOW_INDEX = False
# Availability stays the engine's decision: its loader picks what to do when
# the requested family is missing, and a server-side guard would pre-empt a
# working fallback (see impl/tests/test_device_contract.py, which requires the
# posture to be declared rather than accidentally absent).
DEVICE_ENGINE_RESOLVES = True
DEVICE_SPEC = parse_device(
    DEVICE_SETTING,
    env_var=DEVICE_ENV,
    families=DEVICE_FAMILIES,
    allow_index=False,
    note="Chatterbox takes a device family; pin a GPU with CUDA_VISIBLE_DEVICES",
)
# The canonical device string is what the grammar validated, not the raw env
# value: parse_device strips surrounding whitespace, and everything downstream
# (the loader, /health, /capabilities) must see exactly what was accepted.
DEVICE = DEVICE_SPEC.requested


def _validate_config() -> None:
    """Fail fast on bad configuration instead of partway through a model download."""
    if T3_MODEL not in MULTILINGUAL_T3_MODELS and not T3_MODEL.endswith(".safetensors"):
        raise ValueError(
            f"CHATTERBOX_T3_MODEL must be one of {sorted(MULTILINGUAL_T3_MODELS)} "
            f"or a .safetensors filename, got {T3_MODEL!r}"
        )


_validate_config()

SEED_MIN = 1
SEED_MAX = 1000

# Heuristic lower bound: below this the speaker encoder / decoder conditioning
# degrade to near-garbage.  The model itself does not enforce a minimum.
MIN_PROMPT_DURATION_S = 2.0

# Sanity valve for the request payload: the fleet's MAX_AUDIO_B64_CHARS (10M
# base64 chars) decodes to ~7.5 MB, which is ~156 s of 24 kHz 16-bit mono (48
# kB/s).  Not a model limitation -- the reference clip is truncated to 10 s
# internally.
MAX_AUDIO_B64_LEN = MAX_AUDIO_B64_CHARS

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

# Dynamic Literal built from the engine's own language table, so the request
# schema, the /capabilities enum, and engine-side validation share one
# source.  Built via the shared helper to pin canonical sorted order rather
# than relying on the dict's insertion order (see
# tts_engine_common.canonical_language_literal for the pydantic Literal
# collision that makes relying on declaration order unsafe).
Language = canonical_language_literal(SUPPORTED_LANGUAGES)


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
            "Reference voice sample (roughly 10 s works well) as a base64 "
            "string.  Any container soundfile can decode (WAV, MP3, OGG, "
            "FLAC, ...).  The model uses only its first 10 s."
        ),
    )
    language: Language | None = Field(
        DEFAULT_LANGUAGE,
        description=(
            "Two-letter language code, e.g. 'en', 'fr', 'zh' "
            f"(supported: {', '.join(SUPPORTED_LANGUAGES)}).  "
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

    # --- engine-specific tuning (defaults mirror the model's own defaults) --
    exaggeration: float = Field(
        0.5,
        ge=0.0,
        le=2.0,
        description=(
            "Expression/energy boost (README: ~0.5 general use, ~0.7+ for "
            "dramatic speech).  Higher values tend to speed up delivery."
        ),
    )
    cfg_weight: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description=(
            "Classifier-free guidance weight (README: ~0.5 general use, ~0.3 "
            "for fast-talking references or to reduce accent bleed from a "
            "foreign-language reference clip)."
        ),
    )
    temperature: float = Field(
        0.8,
        gt=0.0,
        le=2.0,
        description=(
            "Sampling temperature for the T3 language model.  Must be "
            "positive: T3.inference() scales the logits by 1/temperature "
            "with no guard of its own, so 0 turns every probability into "
            "NaN and sampling dies mid-generation (500).  This server has "
            "no greedy switch — send a small positive value instead."
        ),
    )
    repetition_penalty: float = Field(
        1.2,
        ge=1.0,
        le=2.0,
        description="Penalty applied to repeated speech tokens.",
    )
    min_p: float = Field(
        0.05,
        ge=0.0,
        le=1.0,
        description="Min-p sampling threshold.",
    )
    top_p: float = Field(
        1.0,
        ge=0.0,
        le=1.0,
        description="Nucleus (top-p) sampling threshold.",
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
        description="Per-request id; prefixes this request's server log "
        "lines and closes the detail of any 500 it raises.",
    )


class HealthResponse(CoreHealthResponse):
    """The /health core from tts_engine_common, with this engine's serverType.

    model/device pick up the import-time config; version carries the shared
    RELEASE_VERSION constant — overriding it here is how a server drifts.
    """

    serverType: Literal["Chatterbox"] = "Chatterbox"
    model: str = MODEL_LABEL
    device: str = DEVICE


# ---------------------------------------------------------------------------
# Capabilities (derived from SynthesisRequest — single source of truth)
# ---------------------------------------------------------------------------

CAPABILITIES = build_capabilities(
    SynthesisRequest,
    engine="chatterbox",
    model=MODEL_LABEL,
    device=DEVICE,
    sample_rate=S3GEN_SR,
    watermarked=True,  # the PerTh watermark is applied inside the library
    endpoint="/synthesize",
    reference_audio={
        "required": True,
        "formats": ["wav", "mp3", "ogg", "flac"],
        "min_duration_s": MIN_PROMPT_DURATION_S,
        "note": (
            "Only the first 10 s are used for speaker conditioning; longer "
            "clips are truncated."
        ),
    },
    languages=list(canonical_language_codes(SUPPORTED_LANGUAGES)),
    overrides={
        "exaggeration": {"step": 0.05},
        "cfg_weight": {"step": 0.05},
        "temperature": {"step": 0.05},
        "repetition_penalty": {"step": 0.05, "advanced": True},
        "min_p": {"step": 0.01, "advanced": True},
        "top_p": {"step": 0.01, "advanced": True},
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
    title="Chatterbox Cloning API",
    description=(
        "REST API around Chatterbox Multilingual.  Send text + a reference "
        "audio sample and get back cloned speech.  Synthesis requests are "
        "serialized (single shared model).  Machine-readable parameter "
        "metadata at GET /capabilities."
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
# Runtime — thin wrapper around the Chatterbox model
# ---------------------------------------------------------------------------


@dataclass
class ChatterboxRuntime:
    """Holds the loaded model and its metadata for the lifetime of the server."""

    model: ChatterboxMultilingualTTS
    sample_rate: int
    device: str


_runtime: ChatterboxRuntime | None = None

# Chatterbox.generate() with a fresh audio_prompt_path rewrites the model's
# shared `conds` state in place, so concurrent requests would stomp on each
# other's speaker conditioning.  Serialize synthesis; single-GPU throughput
# is the bottleneck anyway.
_synthesis_lock = threading.Lock()


def _get_runtime() -> ChatterboxRuntime:
    """Return the global runtime, loading the model once on first call."""
    global _runtime
    if _runtime is None:
        logger.info(
            "Loading %s on device '%s' (first run downloads from HuggingFace) ...",
            MODEL_LABEL,
            DEVICE,
        )
        model = ChatterboxMultilingualTTS.from_pretrained(
            device=DEVICE,
            t3_model=T3_MODEL,
        )
        _runtime = ChatterboxRuntime(
            model=model,
            sample_rate=model.sr,
            device=DEVICE,
        )
        logger.info(
            "Model loaded successfully. Sampling rate: %d Hz, device: %s",
            _runtime.sample_rate,
            DEVICE,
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
    <head><title>Chatterbox REST API</title></head>
    <body>
        <h1>Chatterbox Cloning REST API</h1>
        <p>Model: <code>{MODEL_LABEL}</code> on <code>{DEVICE}</code>.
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

    The full parameter list is documented at GET /capabilities; the request
    schema mirrors it exactly (same model, no drift).
    """
    # Minted at entry, not at response time (issue #82): every log line this
    # request writes is labelled with it, and a 500 can name it.
    fid = new_request_id()

    runtime = _get_runtime()

    # Resolve randomised parameters.
    seed = req.seed if req.seed is not None else random.randint(SEED_MIN, SEED_MAX)

    logger.info(
        "[{}] Synthesizing: seed={}, text_len={}, exaggeration={:.2f}, cfg={:.2f}, "
        "temp={:.2f}, rep_penalty={:.2f}, min_p={:.2f}, top_p={:.2f}, lang={}",
        fid,
        seed,
        len(req.text),
        req.exaggeration,
        req.cfg_weight,
        req.temperature,
        req.repetition_penalty,
        req.min_p,
        req.top_p,
        req.language,
    )

    # Decode and sanity-check the reference audio before touching the model.
    try:
        raw_audio = decode_base64(req.audio_base64)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 audio: {exc}")

    _check_reference_audio(raw_audio)

    prompt_audio_path = write_temp_audio(raw_audio, _TEMP_AUDIO_DIR)

    try:
        # Time the actual synthesis call.
        t0 = time.perf_counter()

        with _synthesis_lock:
            seed_everything(seed)
            wav = runtime.model.generate(
                text=req.text,
                language_id=req.language,  # always a code: null/empty normalized to 'en' (docs/02)
                audio_prompt_path=prompt_audio_path,
                exaggeration=req.exaggeration,
                cfg_weight=req.cfg_weight,
                temperature=req.temperature,
                repetition_penalty=req.repetition_penalty,
                min_p=req.min_p,
                top_p=req.top_p,
            )

        time_used = time.perf_counter() - t0

        # generate() returns a (1, N) float tensor.
        audio_array = wav[0].detach().cpu().numpy()
        sample_rate = runtime.sample_rate

        rtf = compute_rtf(time_used, len(audio_array), sample_rate)

        # Encode the output WAV to base64.
        audio_bytes = numpy_to_wav_bytes(audio_array, sample_rate)
        audio_b64 = base64.b64encode(audio_bytes).decode("ascii")

        audio_duration = len(audio_array) / sample_rate if sample_rate else 0.0
        logger.info(
            "[{}] Synthesis complete: {:.1f} s wall-clock, {:.1f} s audio, RTF={}",
            fid,
            time_used,
            audio_duration,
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

    except Exception as exc:
        logger.error("[{}] Synthesis failed: {}", fid, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"{exc} [fid {fid}]")
    finally:
        # Clean up the temporary reference audio file.
        cleanup_temp(prompt_audio_path)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TEMP_AUDIO_DIR = temp_audio_dir("chatterbox_rest_api")


def seed_everything(seed: int) -> None:
    """Set the random seed across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _check_reference_audio(raw_bytes: bytes) -> None:
    """Header-only decode to reject undecodable or too-short reference clips."""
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
                f"{MIN_PROMPT_DURATION_S:.0f} s is required for usable voice cloning."
            ),
        )


# ---------------------------------------------------------------------------
# Main (for running directly: python server_chatterbox.py)
# ---------------------------------------------------------------------------

# Read at import time like every other knob, not inside `__main__`: a bad
# port names itself (issue #100) instead of dying in bare int() after
# `import uvicorn` already failed for an unrelated reason.
PORT = parse_int_setting("CHATTERBOX_PORT", default="7500")

if __name__ == "__main__":
    import uvicorn

    host = os.getenv("CHATTERBOX_HOST", "0.0.0.0")
    logger.info("Starting Chatterbox REST API server on %s:%d", host, PORT)
    # Pass the app object directly instead of a module path string,
    # so this works regardless of how the file is invoked.
    uvicorn.run(app, host=host, port=PORT, log_level="info")
