"""
FastAPI REST server for LuxTTS voice cloning (github.com/ysharma3501/LuxTTS).

LuxTTS is a lightweight ZipVoice-distilled voice-cloning model that runs at
>150x realtime on GPU and faster than realtime on CPU.  Clients send text
plus a reference audio sample (base64); the server returns the generated
audio as base64-encoded 48 kHz WAV (the dual-head vocoder always outputs
48 kHz — unlike the 24 kHz of most tts-serve engines).

Unlike most tts-serve engines, LuxTTS has no transcript-of-the-reference
field: the engine *always* transcribes the reference clip with Whisper
(openai/whisper-base on GPU, whisper-tiny on CPU) and conditions on that
transcription plus the audio features.  The `reference_text` core field is
deliberately absent from this server (the ASR model itself loads once at
startup).

The encoded reference (Whisper transcript + audio features, from
`encode_prompt()`) is cached per clip.  Sentence-streaming clients send the
same voice clip with every sentence of a reply, and re-encoding it took
~0.6 s per request on an RX 7800 XT — about as long as generating the speech
itself at the default 4 steps.  The cache key is the clip's SHA-256 plus
`prompt_duration` and `prompt_rms` (both change the encoding), so only the
first request with a given clip pays the ASR cost.  The engine only *reads*
the encoded prompt — neither generate path mutates it (`sample()` in
zipvoice/models/zipvoice.py and zipvoice/onnx_modeling.py pad and slice it
into fresh tensors) — so a cache hit gives the same audio as re-encoding,
within the same GPU nondeterminism noted below.  LUX_TTS_PROMPT_CACHE_SIZE
sets how many encodings are kept (default 8, 0 disables the cache).

Likewise there is no language parameter in the engine API: its tokenizer
auto-detects English and Chinese per text segment (other scripts are
dropped).  The `language` field is accepted for API consistency (docs/02)
but is not forwarded to the engine.

Two of the engine's "nothing to speak" crashes are pre-flighted at the server
boundary, because a client that speaks one sentence per request hits them
routinely: text the engine's own tokenizer turns into zero tokens (`...`,
`1234`, Markdown fences, emoji, Cyrillic, Japanese, Korean, ...) is a 422, and
a reference clip whose first `prompt_duration` seconds yield no Whisper
transcript is a 400 that names that window.  Both checks run under the
synthesis lock (the tokenizer normalizes text through a shared, stateful
`inflect` engine) and both fail open, so an engine surprise is never turned
into a new 500.  Measured tokenizer verdicts and the reference-clip gotchas:
server_luxTTS.md.

`seed` is meaningful: the flow-matching solver draws its initial noise from
the PyTorch RNG, so the same seed and inputs reproduce the same *initial
noise*.  Reproducibility of the final audio, though, is device-dependent:
on CPU the whole graph is deterministic and identical inputs + seed yield
bit-identical output, but on CUDA some kernels are non-deterministic, so
repeated runs can differ by ~1e-7 in sample values.  Do not promise
bit-exact reproducibility for GPU generations.

`tail_padding` works around the engine clipping very short sentences (issue
#63).  The engine fixes the output length *before* generating it, from the
reference clip's average speaking rate (frames per token) times the text's
token count, and then speeds that up by an internal, hard-coded factor of
1.3.  A one- or two-word sentence gets too little time from that average and
ends mid-word ("Indeed." came out at 0.32 s).  The server adds a constant
`tail_padding` seconds to the engine's estimate by passing a slightly lower
`speed` — the engine's own length formula, solved for the speed that yields
the padded length — so no engine internals are patched and it works the same
on every device.  0 reproduces the engine's behaviour exactly; the default
0.3 s fixes short sentences and adds only a short pause to long ones.  The
solve is floored at the `speed` field's own minimum (0.1), so a request whose
padding cannot be delivered at any legal speed gets as much of it as that
floor allows — and a log line saying so — rather than a speed the server's own
capabilities document declares invalid.

The padding alone does not save every short sentence: the engine tends to put
the extra time *before* the speech, so many of the one- and two-word
clips still stop at full volume.  Whether one does depends on the initial noise,
so a short clip that ends abruptly is generated again with another seed (see
LUX_TTS_CLIPPED_RETRIES); the response's `seed` is the one that made the
returned audio.  A request that names a `seed`, or sets `tail_padding` to 0, is
never retried.

Model weights are downloaded from HuggingFace (YatharthS/LuxTTS) on first
start.  Set HF_TOKEN in the environment if your checkpoint needs it.

Configuration (environment variables):
    LUX_TTS_MODEL        The model source.  Pass the default HuggingFace id
                         (YatharthS/LuxTTS) to have it downloaded, or a local
                         path to an already-extracted model directory.
                         Default: YatharthS/LuxTTS
                         Note: on the GPU path the engine treats any
                         non-default value as a local path (it only downloads
                         the default id), and on the CPU path the engine
                         ignores this variable entirely and always downloads
                         the default model — that is an upstream LuxTTS bug,
                         not a tts-serve one.
    LUX_TTS_DEVICE       Device to load the model on: 'cuda', 'mps', or 'cpu'.
                         Default: cuda.  Two deliberate limits, both inherited
                         from the engine (zipvoice):
                         - 'cuda:<index>' is NOT accepted.  The loader builds
                           its device as torch.device(device, 0)
                           (zipvoice/modeling_utils.py), so an ordinal in the
                           string is dead weight at best and an outright
                           torch error at worst.  Pin a GPU with
                           CUDA_VISIBLE_DEVICES=1 instead.
                         - availability is the engine's decision, not this
                           server's: if 'cuda' is requested but unavailable it
                           falls back to MPS, then CPU (luxvoice.py) -- the
                           runtime echoes that resolved device, so a CPU box
                           still works with the default value.
                         The shared grammar (docs/01 D8) is still checked at
                         import time, so a typo fails before any download.
    LUX_TTS_THREADS      CPU ONNX thread count (CPU device only).
                         Default: 4
    LUX_TTS_PROMPT_CACHE_SIZE
                         How many encoded reference prompts to keep in memory
                         (least recently used evicted first).  0 disables
                         caching, so every request re-encodes its reference.
                         Default: 8
    LUX_TTS_CLIPPED_RETRIES
                         How many more times to generate a short clip that ends
                         abruptly, each with a new random seed.  0 disables.
                         Default: 2
    LUX_TTS_HOST         Bind host for `python server_luxTTS.py`.
                         Default: 0.0.0.0
    LUX_TTS_PORT         Bind port for `python server_luxTTS.py`.
                         Default: 7500

Extra dependencies beyond the LuxTTS repository:
    # LuxTTS is a git repo, not a PyPI package, and one of its dependencies
    # (linacodec) is git-only: a plain `pip install ./LuxTTS` fails resolving
    # it (it is not on PyPI).  Install in two steps:
    git clone https://github.com/ysharma3501/LuxTTS.git
    cd LuxTTS
    pip install -r requirements.txt  # deps; linacodec resolved from git here
    pip install . --no-deps          # the zipvoice package itself
    cd ..
    # (with uv a single `uv pip install .` works — uv honours the repo's
    # [tool.uv.sources] git pin for linacodec)
    pip install fastapi uvicorn loguru soundfile
    pip install ../tts-engine-common # in-repo copy; or: pip install -e ../tts-engine-common

Usage:
    python server_luxTTS.py
    # or: uvicorn server_luxTTS:app --host 0.0.0.0 --port 7500
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
import os
import random
import threading
import time
from collections import OrderedDict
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

from zipvoice.luxvoice import LuxTTS
from tts_engine_common import (
    DEFAULT_LANGUAGE,
    CoreHealthResponse,
    MAX_AUDIO_B64_CHARS,
    RELEASE_VERSION,
    CoreSynthesisResponse,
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
    parse_int_setting,
    temp_audio_dir,
    validate_language_code,
    write_temp_audio,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_NAME_OR_PATH = os.getenv("LUX_TTS_MODEL", "YatharthS/LuxTTS")
DEVICE_ENV = "LUX_TTS_DEVICE"
DEVICE_SETTING = os.getenv(DEVICE_ENV, "cuda")
THREADS = parse_int_setting("LUX_TTS_THREADS", default="4")
# Encoded reference prompts kept in memory (issue #62).  The range opinion
# (>= 0; 0 disables) lives here, beside the knob (D11), not in the parser.
PROMPT_CACHE_SIZE = parse_int_setting("LUX_TTS_PROMPT_CACHE_SIZE", default="8")
# Extra generations for a short clip that ends abruptly (>= 0; 0 disables).
CLIPPED_RETRIES = parse_int_setting("LUX_TTS_CLIPPED_RETRIES", default="2")

# What this engine can serve; grammar rules are shared (docs/01 D8) and this
# replaces the old membership tuple.
#
# No 'cuda:<index>', and this is measured, not caution: the engine loads with
# `params.device = torch.device(device, 0)` (zipvoice/modeling_utils.py), which
# hard-codes the ordinal, and its device fallback test is `if device == 'cuda'`
# (zipvoice/luxvoice.py).  Accepting 'cuda:1' here would therefore either die
# inside torch or silently put the model on GPU 0 while the response claims
# GPU 1.  CUDA_VISIBLE_DEVICES is the way to pick a GPU for this engine.
DEVICE_FAMILIES = ("cuda", "mps", "cpu")
DEVICE_ALLOW_INDEX = False
# Availability likewise stays the engine's: luxvoice.py falls back cuda -> mps
# -> cpu on purpose, and the runtime echoes model.device, so a server-side
# "this box has no CUDA" guard would break a fallback that works (and make the
# default value unusable on a CPU box).  Declared explicitly so the contract
# test can tell "deliberately absent" from "nobody thought of it".
DEVICE_ENGINE_RESOLVES = True
DEVICE_SPEC = parse_device(
    DEVICE_SETTING,
    env_var=DEVICE_ENV,
    families=DEVICE_FAMILIES,
    allow_index=False,
    note="the engine pins GPU 0 (torch.device(device, 0)); pin a GPU with "
    "CUDA_VISIBLE_DEVICES",
)
# The canonical device string is what the grammar validated, not the raw env
# value: parse_device strips surrounding whitespace, and the engine compares
# this string to its own literals -- a padded ' cuda ' would read as neither
# 'cuda' nor 'cpu' and pick a path nobody asked for.
DEVICE = DEVICE_SPEC.requested


SEED_MIN = 1
SEED_MAX = 1000


def _validate_config() -> None:
    """Fail fast on bad configuration instead of partway through a model download."""
    if THREADS < 1:
        raise ValueError(
            f"LUX_TTS_THREADS must be a positive integer, got {THREADS}"
        )
    if PROMPT_CACHE_SIZE < 0:
        raise ValueError(
            f"LUX_TTS_PROMPT_CACHE_SIZE must be 0 or more, got {PROMPT_CACHE_SIZE}"
        )
    # The upper bound is the number of other seeds there are to try.
    if not 0 <= CLIPPED_RETRIES < SEED_MAX:
        raise ValueError(
            f"LUX_TTS_CLIPPED_RETRIES must be between 0 and {SEED_MAX - 1}, "
            f"got {CLIPPED_RETRIES}"
        )


_validate_config()

# The dual-head vocoder (48 kHz head merged with a 24 kHz head upsampled to
# 48 kHz) always outputs 48 kHz audio; return_smooth only selects which head
# provides the low end, never the rate.  Confirmed against the engine's
# own output, not assumed.
SAMPLE_RATE = 48000

# The engine README's explicit lower bound for usable voice cloning.
MIN_PROMPT_DURATION_S = 3.0

# The engine multiplies every requested speed by this before sizing the
# output (`speed = speed * 1.3` in both zipvoice's generate() and
# generate_cpu()).  padded_speed() must undo it to hit an exact padding;
# keep it in sync with the engine if it ever changes the factor.
ENGINE_SPEED_FACTOR = 1.3

# Seconds per engine feature frame (24 kHz features, hop 256).  The loaded
# engine reports its own value (feature_extractor.frame_shift, itself
# hop_length / sampling_rate — seconds, not samples); this is the fallback if a
# future engine version stops exposing it.
DEFAULT_FRAME_SHIFT_S = 256 / 24000

# Floor for the `speed` request field (see below).  Also the floor for the
# speed tail_padding's solve hands the engine: the solve is unbounded downward,
# so without it a one-word sentence at a large tail_padding would forward a
# speed this server's own API declares invalid.
SPEED_MIN = 0.1

# When a clip counts as cut off: some 10 ms frame in its last 30 ms is within
# 25 dB of its loudest frame.  Speech that finished has decayed further by then.
# Only clips up to CLIPPED_MAX_DURATION_S are judged: longer sentences are
# rarely cut, and retrying them would cost more than it saves.
CLIPPED_FRAME_S = 0.01
CLIPPED_TAIL_FRAMES = 3
CLIPPED_END_LEVEL_DB = -25.0
CLIPPED_MAX_DURATION_S = 1.5

# Sanity valve for the request payload: the fleet's MAX_AUDIO_B64_CHARS (10M
# base64 chars) decodes to ~7.5 MB, which is ~78 s of 48 kHz 16-bit mono (96
# kB/s).
MAX_AUDIO_B64_LEN = MAX_AUDIO_B64_CHARS

# How much of a rejected text goes into the log line.  The whole text is
# logged nowhere (chat replies carry user data); a prefix is enough to tell
# "the client sent a bare ..." from "the engine's normalizer died".
REJECTED_TEXT_PREVIEW_CHARS = 80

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
            "Text to synthesize, e.g. 'Hello there'.  The engine's tokenizer "
            "keeps ASCII letters, Chinese characters and <pinyin>/[tag] parts "
            "and drops everything else, so text made only of punctuation, "
            "digits, emoji or other scripts (Cyrillic, Greek, Japanese, "
            "Korean, Arabic, ...) has nothing to speak and is rejected with 422."
        ),
    )
    audio_base64: str = Field(
        ...,
        min_length=1,
        max_length=MAX_AUDIO_B64_LEN,
        description=(
            "Reference voice sample (roughly 10 s works well) as a base64 "
            "string.  Any container soundfile can decode (WAV, MP3, OGG, "
            "FLAC, ...).  The engine transcribes it with Whisper for "
            "conditioning (there is no transcript field); only its first "
            "prompt_duration seconds are used."
        ),
    )
    language: str | None = Field(
        DEFAULT_LANGUAGE,
        description=(
            "Two-letter language code, e.g. 'en' or 'zh'.  Accepted for API "
            "consistency but not forwarded — the engine has no language "
            "parameter; its tokenizer auto-detects English and Chinese per "
            "text segment (other scripts are dropped).  "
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
    num_steps: int = Field(
        4,
        ge=1,
        le=32,
        description=(
            "Flow-matching sampling steps.  The model is distilled for 4 "
            "(README: 3-4 is best for efficiency); higher is slower with "
            "diminishing quality."
        ),
    )
    guidance_scale: float = Field(
        3.0,
        ge=0.0,
        le=10.0,
        description="Classifier-free guidance scale.",
    )
    t_shift: float = Field(
        0.5,
        gt=0.0,
        le=3.0,
        description=(
            "Flow-matching time shift (README: higher can sound better but "
            "with worse word error rate)."
        ),
    )
    speed: float = Field(
        1.0,
        ge=SPEED_MIN,
        le=3.0,
        description=(
            "Speaking-speed control (1.0 = natural; lower = slower).  "
            "tail_padding lowers the speed actually sent to the engine, but "
            "never below this floor."
        ),
    )
    return_smooth: bool = Field(
        False,
        description=(
            "Use the 24 kHz vocoder head (upsampled to 48 kHz) instead of "
            "the full-band 48 kHz head.  Try this if you hear metallic "
            "artifacts (README)."
        ),
    )
    prompt_duration: float = Field(
        5.0,
        ge=1.0,
        le=1000.0,
        description=(
            "Seconds of the reference clip to use for conditioning "
            "(README: lower can speed up inference; 1000 if you find "
            "artifacts)."
        ),
    )
    prompt_rms: float = Field(
        0.001,
        ge=0.0,
        le=1.0,
        description=(
            "Target RMS for the reference clip (README: higher makes it "
            "sound louder, ~0.01 recommended; engine default 0.001)."
        ),
    )
    tail_padding: float = Field(
        0.3,
        ge=0.0,
        le=2.0,
        description=(
            "Extra seconds added to the engine's estimate of the output "
            "length.  The engine sizes speech from the reference's average "
            "speaking rate, which leaves very short sentences too little time "
            "so they end mid-word (issue #63).  0 = the engine's own "
            "estimate.  Capped at 2 s because the padding is bought by lowering "
            "the speed actually sent to the engine: past that a one-word "
            "sentence would need a speed below this field's own floor, and the "
            "server delivers as much padding as that floor allows instead."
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
        # docs/02: the API speaks two-letter codes.  There is no 'auto'
        # sentinel: the engine always auto-detects and offers no way to
        # influence it, so exposing 'auto' would be a no-op lie.
        return validate_language_code(v)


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

    serverType: Literal["LuxTTS"] = "LuxTTS"
    model: str = MODEL_NAME_OR_PATH
    device: str = DEVICE


# ---------------------------------------------------------------------------
# Capabilities (derived from SynthesisRequest — single source of truth)
# ---------------------------------------------------------------------------

CAPABILITIES = build_capabilities(
    SynthesisRequest,
    engine="lux-tts",
    model=MODEL_NAME_OR_PATH,
    device=DEVICE,
    sample_rate=SAMPLE_RATE,
    watermarked=False,
    endpoint="/synthesize",
    reference_audio={
        "required": True,
        "formats": ["wav", "mp3", "ogg", "flac"],
        "min_duration_s": MIN_PROMPT_DURATION_S,
        "note": (
            "The engine transcribes the reference clip with Whisper "
            "(openai/whisper-base on GPU, whisper-tiny on CPU) — there is "
            "no transcript field.  The server caches the encoded result per "
            "clip (and prompt_duration/prompt_rms), so only the first request "
            "with a given clip pays the ASR cost.  Only the first "
            "prompt_duration seconds are used, transcription included: a clip "
            "that opens with silence inside that window is a 400, so lead "
            "with speech (or raise prompt_duration).  Roughly 10 s of clean "
            "speech clones best.  The first request after startup also pays a "
            "one-time librosa initialisation (~10 s)."
        ),
    },
    languages=None,  # no fixed list; two-letter codes (docs/02), not forwarded
    overrides={
        "num_steps": {"step": 1},
        "guidance_scale": {"step": 0.1},
        "t_shift": {"step": 0.05},
        "speed": {"step": 0.05},
        "prompt_duration": {"step": 1},
        "prompt_rms": {"step": 0.001, "advanced": True},
        # Not `advanced`, unlike its neighbours above: it works around an engine
        # bug, but 0.3 s is the *recommended* setting now, so it belongs where a
        # client's default rendering can see it.  0 restores engine behaviour.
        "tail_padding": {"step": 0.05},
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
    _prompt_cache.clear()  # cached prompts hold device tensors
    if _runtime is not None:
        del _runtime.model
        _runtime = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("Model unloaded and CUDA cache cleared.")


app = FastAPI(
    title="LuxTTS Voice Cloning API",
    description=(
        "REST API around LuxTTS.  Send text + a reference audio sample and "
        "get back cloned speech.  Synthesis requests are serialized (single "
        "shared model).  Machine-readable parameter metadata at "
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
# Runtime — thin wrapper around the LuxTTS model
# ---------------------------------------------------------------------------


@dataclass
class LuxTTSRuntime:
    """Holds the loaded model and its metadata for the lifetime of the server."""

    model: LuxTTS
    sample_rate: int
    device: str
    frame_shift_s: float = DEFAULT_FRAME_SHIFT_S


_runtime: LuxTTSRuntime | None = None

# generate_speech() mutates the shared vocoder's `return_48k` flag in place
# on every call, and the Whisper pipeline plus the model itself carry
# per-call state — concurrent requests would stomp on each other.
# Serialize synthesis; single-device throughput is the bottleneck anyway.
_synthesis_lock = threading.Lock()


class PromptCache:
    """Least-recently-used cache of ``encode_prompt()`` results (issue #62).

    ``encode_prompt()`` runs a Whisper transcription plus feature extraction
    (~0.6 s per call on an RX 7800 XT, about half the wall-clock of a short
    sentence), and sentence-streaming clients resend the same reference clip
    with every sentence.  The engine has no cache of its own, so the server
    keeps one.  The key is (SHA-256 of the reference clip, prompt_duration,
    prompt_rms) — exactly the inputs ``process_audio`` consumes, so a
different clip, a different conditioning window, or a different target RMS
    is a different prompt, and none is ever confused with another.

    Reuse is safe because the engine only *reads* the encoded prompt:
    ``generate()`` (GPU) and ``generate_cpu()`` (ONNX) pad and slice it into
    fresh tensors and never write to it, so a hit hands ``generate_speech()``
    exactly what a re-encode would have.

    Not thread-safe on its own — ``get``/``put`` are called only while
    holding ``_synthesis_lock``.  ``max_entries`` of 0 disables caching (every
    request re-encodes).  Entries hold device tensors, so the shutdown path
    clears the cache along with the model.
    """

    def __init__(self, max_entries: int):
        self.max_entries = max_entries
        self._entries: OrderedDict[tuple, dict] = OrderedDict()

    @staticmethod
    def key(raw_audio: bytes, duration: float, rms: float) -> tuple:
        return (hashlib.sha256(raw_audio).hexdigest(), float(duration), float(rms))

    def get(self, key: tuple) -> dict | None:
        encoded = self._entries.get(key)
        if encoded is not None:
            self._entries.move_to_end(key)
        return encoded

    def put(self, key: tuple, encoded: dict) -> None:
        if self.max_entries <= 0:
            return
        self._entries[key] = encoded
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


_prompt_cache = PromptCache(PROMPT_CACHE_SIZE)


def _get_runtime() -> LuxTTSRuntime:
    """Return the global runtime, loading the model once on first call."""
    global _runtime
    if _runtime is None:
        logger.info(
            "Loading LuxTTS model '{}' on device '{}' (first run downloads "
            "from HuggingFace) ...",
            MODEL_NAME_OR_PATH,
            DEVICE,
        )
        model = LuxTTS(MODEL_NAME_OR_PATH, device=DEVICE, threads=THREADS)
        # model.device is the engine's *resolved* device: it silently
        # falls back cuda -> mps -> cpu when the requested device is
        # unavailable, so echo that rather than the configured value.
        _runtime = LuxTTSRuntime(
            model=model,
            sample_rate=SAMPLE_RATE,
            device=str(model.device),
            # Guarded at both levels on purpose: an engine version that stops
            # exposing `frame_shift` might as easily stop hanging the feature
            # extractor off the model, and a bare `model.feature_extractor`
            # would turn that into an AttributeError inside the load path — a
            # server that will not start, which is the opposite of a fallback.
            frame_shift_s=float(
                getattr(
                    getattr(model, "feature_extractor", None),
                    "frame_shift",
                    DEFAULT_FRAME_SHIFT_S,
                )
            ),
        )
        logger.info(
            "Model loaded successfully. Sampling rate: {} Hz, device: {}",
            _runtime.sample_rate,
            _runtime.device,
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
    <head><title>LuxTTS REST API</title></head>
    <body>
        <h1>LuxTTS Voice Cloning REST API</h1>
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

    The full parameter list is documented at GET /capabilities; the request
    schema mirrors it exactly (same model, no drift).
    """
    # Minted at entry, not at response time (issue #82): every log line this
    # request writes is labelled with it, and a 500 can name it.
    fid = new_request_id()

    runtime = _get_runtime()

    # Resolve randomised seed.
    seed = req.seed if req.seed is not None else random.randint(SEED_MIN, SEED_MAX)

    logger.info(
        "[{}] Synthesizing: seed={}, text_len={}, steps={}, guidance={:.1f}, "
        "t_shift={:.2f}, speed={:.2f}, smooth={}, prompt_dur={:.0f}s, "
        "prompt_rms={:.3f}, tail_padding={:.2f}s, lang={} (not forwarded)",
        fid,
        seed,
        len(req.text),
        req.num_steps,
        req.guidance_scale,
        req.t_shift,
        req.speed,
        req.return_smooth,
        req.prompt_duration,
        req.prompt_rms,
        req.tail_padding,
        req.language,
    )

    # Decode and sanity-check the reference audio before touching the model.
    try:
        raw_audio = decode_base64(req.audio_base64)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 audio: {exc}")

    _check_reference_audio(raw_audio)

    # The prompt cache is keyed by clip *content* (issue #62), not by this
    # request's temp file, so the per-miss UUID staging below needs no
    # content-hashing of its own.
    cache_key = PromptCache.key(raw_audio, req.prompt_duration, req.prompt_rms)
    # Written only on a cache miss: the engine loads prompt audio from a file
    # path (librosa).
    prompt_audio_path: str | None = None

    try:
        # Time the actual synthesis call.  On a cache miss this includes the
        # ASR transcription — part of the request's cost, not setup.
        t0 = time.perf_counter()

        with _synthesis_lock:
            # Nothing for the engine to say?  Ask before the engine does: an
            # empty token list sends the duration prediction to zero (or,
            # on the ONNX/CPU graph, negative) frames of new audio, and the
            # vocoder aborts in its first Conv1d — a bare 500 no client can
            # act on.  Inside the lock: the engine tokenizer normalizes text
            # through a shared, stateful inflect engine.  First in the lock,
            # before the cache lookup: an unspeakable text rejects without
            # staging or encoding anything.
            text_tokens = _check_text_is_speakable(fid, runtime, req.text)
            encoded_prompt = _prompt_cache.get(cache_key)
            if encoded_prompt is None:
                prompt_audio_path = write_temp_audio(raw_audio, _TEMP_AUDIO_DIR)
                encoded_prompt = runtime.model.encode_prompt(
                    prompt_audio_path,
                    duration=req.prompt_duration,
                    rms=req.prompt_rms,
                )
                # Cached before the transcription check below on purpose: the
                # cache is a memo of encode_prompt(), and a clip that yields no
                # transcript yields the same (empty) prompt next time — the 400
                # verdict stays stable and a known-bad clip is not re-encoded.
                _prompt_cache.put(cache_key, encoded_prompt)
                logger.info(
                    "[{}] Reference encoded (prompt cache miss; {} clip(s) cached)",
                    fid,
                    len(_prompt_cache),
                )
            else:
                logger.info(
                    "[{}] Reference taken from the prompt cache (not re-encoded)",
                    fid,
                )
            # Same failure class, one step later: if Whisper found no "en"/"zh"
            # speech in the clip's transcribable window, the prompt token count
            # is 0 and the duration prediction divides by it.
            _check_reference_was_transcribed(
                fid, encoded_prompt, req.prompt_duration
            )
            # tail_padding: the speed handed to the engine is solved so its
            # own length formula produces tail_padding extra seconds (issue
            # #63); with padding 0 it is the requested speed unchanged.  The
            # token count comes from the pre-flight above rather than a second
            # trip through the same stateful tokenizer.
            speed = _speed_with_tail_padding(
                fid, runtime, req, encoded_prompt, text_tokens
            )
            sample_rate = runtime.sample_rate

            def generate(attempt_seed: int):
                # Seed after the encode-or-hit, right before generation: the
                # seed then governs only the solver's noise, so a cache hit and
                # a miss give the same audio for the same seed — any RNG use
                # inside encoding would otherwise make them diverge.
                seed_everything(attempt_seed)
                # The engine's `language` value is not forwarded: it has no
                # language parameter (docs/02 no-support case).
                wav = runtime.model.generate_speech(
                    req.text,
                    encoded_prompt,
                    num_steps=req.num_steps,
                    guidance_scale=req.guidance_scale,
                    t_shift=req.t_shift,
                    speed=speed,
                    return_smooth=req.return_smooth,
                )
                # A (1, N) float tensor in [-1, 1] on CPU.
                return wav.detach().cpu().numpy().reshape(-1)

            if CLIPPED_RETRIES and req.seed is None and req.tail_padding > 0:
                audio_array, seed = _generate_unclipped(
                    fid, generate, seed, sample_rate
                )
            else:
                audio_array = generate(seed)

        time_used = time.perf_counter() - t0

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

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("[{}] Synthesis failed: {}", fid, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"{exc} [fid {fid}]")
    finally:
        # Clean up the temporary reference audio file — a cache miss only;
        # a hit never wrote one.
        if prompt_audio_path is not None:
            cleanup_temp(prompt_audio_path)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TEMP_AUDIO_DIR = temp_audio_dir("lux_tts_rest_api")


def seed_everything(seed: int) -> None:
    """Set the random seed across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def padded_speed(
    prompt_frames: float,
    prompt_tokens: int,
    text_tokens: int,
    speed: float,
    pad_frames: float,
) -> float:
    """Return the ``speed`` to pass so the engine sizes the text part of its
    output ``pad_frames`` longer than it would at ``speed``.

    The engine's length estimate (zipvoice's ratio duration,
    ``forward_text_inference_ratio_duration``), with its internal factor
    f = ENGINE_SPEED_FACTOR applied to the passed speed s:

        text_frames(s) = prompt_frames / prompt_tokens * text_tokens / (s * f)

    Solving text_frames(s') = text_frames(speed) + pad_frames for s' gives
    the value below.  Degenerate inputs (no padding, empty token lists)
    return ``speed`` unchanged, so the engine behaves as it always did.
    """
    if pad_frames <= 0 or prompt_frames <= 0 or prompt_tokens <= 0 or text_tokens <= 0:
        return speed
    rate = prompt_frames / prompt_tokens * text_tokens
    return rate / (rate / speed + ENGINE_SPEED_FACTOR * pad_frames)


def _speed_with_tail_padding(
    fid: str,
    runtime: LuxTTSRuntime,
    req: SynthesisRequest,
    encoded_prompt: dict,
    text_tokens: int | None,
) -> float:
    """The ``speed`` to hand ``generate_speech()`` for this request.

    With ``tail_padding`` at 0 that is ``req.speed`` unchanged — the
    engine's original behaviour.  Otherwise ``padded_speed()`` solves the
    engine's length formula for the lower speed that makes the *text part*
    of the output ``tail_padding`` seconds longer, so only short sentences
    are noticeably affected (a constant pad is a large share of a one-word
    sentence and a small share of a long one).

    ``text_tokens`` is the count the speakability pre-flight already took from
    the engine's tokenizer — the same call ``generate()`` makes, so the counts
    agree by construction and the stateful ``inflect`` normalizer is not run
    twice per request.  ``None`` means that pre-flight could not tokenize at
    all.

    Never below ``SPEED_MIN``, which is also the floor of the ``speed`` field:
    the solve has no floor of its own, and one word at a 2 s pad solves to a
    third of it.  Delivering less padding than was asked for is the smaller
    surprise — the alternative is forwarding a speed this server's own
    capabilities document declares invalid, silently.

    Fails open like the pre-flight checks: an encode dict of a shape this
    server did not anticipate falls back to ``req.speed`` — a padding
    computation must never turn a valid request into a new 500 (the same rule
    the pre-flight docstrings pin).
    """
    if req.tail_padding <= 0:
        return req.speed
    if not text_tokens:
        # The pre-flight 422s a text that genuinely tokenizes to nothing, so
        # this is the "the tokenizer raised" path: pad nothing rather than guess.
        return req.speed
    try:
        solved = padded_speed(
            prompt_frames=float(encoded_prompt["prompt_features_lens"][0]),
            prompt_tokens=len(encoded_prompt["prompt_tokens"][0]),
            text_tokens=text_tokens,
            speed=req.speed,
            pad_frames=req.tail_padding / runtime.frame_shift_s,
        )
    except Exception as exc:
        logger.warning(
            "[{}] tail_padding could not be applied ({}); "
            "speed={:.2f} passed through unchanged",
            fid,
            exc,
            req.speed,
        )
        return req.speed
    if solved < SPEED_MIN:
        logger.info(
            "[{}] tail_padding={:.2f}s needs speed {:.3f} to deliver, below the "
            "speed floor of {:.1f}; padding only as far as the floor allows",
            fid,
            req.tail_padding,
            solved,
            SPEED_MIN,
        )
        return SPEED_MIN
    return solved


def _clipped_end_level(samples, sample_rate: int) -> float | None:
    """How loud a cut-off short clip ends, in dB relative to its loudest frame.

    ``None`` means "not cut off": the clip decays before its end, is longer than
    ``CLIPPED_MAX_DURATION_S``, or is too short or silent to tell.
    """
    frame = int(sample_rate * CLIPPED_FRAME_S)
    n = len(samples)
    if n < frame * (CLIPPED_TAIL_FRAMES + 1) or n > sample_rate * CLIPPED_MAX_DURATION_S:
        return None
    values = [float(v) for v in samples]
    # Framed from the end, so the last samples are always covered.
    powers = [
        sum(v * v for v in values[end - frame : end]) / frame
        for end in range(n, frame - 1, -frame)
    ]
    loudest, tail = max(powers), max(powers[:CLIPPED_TAIL_FRAMES])
    if loudest <= 0 or tail <= 0:
        return None
    level = 10 * math.log10(tail / loudest)
    return level if level > CLIPPED_END_LEVEL_DB else None


def _generate_unclipped(fid: str, generate, seed: int, sample_rate: int):
    """``generate(seed)``, again with other seeds while the clip is cut off.

    Returns ``(audio, seed)`` of the first attempt that is not cut off or, once
    ``CLIPPED_RETRIES`` is used up, of the one with the quietest ending.
    """
    # Drawn before the first generate(): that reseeds the global RNG, so a draw
    # after it would be a fixed function of the seed that just failed.
    others = [s for s in range(SEED_MIN, SEED_MAX + 1) if s != seed]
    seeds = [seed, *random.sample(others, CLIPPED_RETRIES)]
    best = None
    for attempt, attempt_seed in enumerate(seeds, start=1):
        audio = generate(attempt_seed)
        level = _clipped_end_level(audio, sample_rate)
        if level is None:
            return audio, attempt_seed
        logger.info(
            "[{}] Short clip ends abruptly ({:.0f} dB; seed={}, attempt {} of {})",
            fid,
            level,
            attempt_seed,
            attempt,
            len(seeds),
        )
        if best is None or level < best[0]:
            best = (level, audio, attempt_seed)
    return best[1], best[2]


def _check_text_is_speakable(
    fid: str, runtime: LuxTTSRuntime, text: str
) -> int | None:
    """Reject text the engine's own tokenizer turns into nothing.

    Returns the token count (so the ``tail_padding`` solve can reuse it
    instead of tokenizing the same string a second time through the same
    stateful normalizer), or ``None`` when the tokenizer raised and no count
    could be established.

    ``EmiliaTokenizer.get_segment`` (``zipvoice/tokenizer/tokenizer.py``)
    classifies every character as Chinese (U+4E00–U+9FA5), "en" (ASCII
    A–Z/a–z) or "other", and silently drops whole "other" segments.  A text
    made up entirely of "other" characters — punctuation, digits, markdown
    fences, emoji, or any non-Latin/non-Chinese script — therefore tokenizes
    to an EMPTY token list, and the engine has no path for that:
    ``forward_text_inference_ratio_duration`` predicts exactly (or, on the
    ONNX/CPU graph, fewer than) the prompt length, so zero frames of new
    audio reach the vocoder, which aborts in its first Conv1d —
    ``Calculated padded input size per channel: (6). Kernel size: (7)`` —
    and the client gets a 500 it cannot do anything about.

    Asking the engine's tokenizer is the only rule that cannot drift (it also
    catches the square-bracket case: a lone ``[laughs]`` maps to no token ids
    even though it is full of letters).  It is sub-millisecond text work, but
    it shares the tokenizer's stateful normalizers (``EnglishTextNormalizer``
    keeps one ``inflect.engine()`` on the tokenizer object), so callers must
    hold ``_synthesis_lock`` — and clients see the rejection in queue order,
    after whatever generation is already in flight.

    If the tokenizer *raises*, the request is left alone: a pre-flight must not
    invent an error the engine would not have reported.  Note the tokenizer
    partly hides that case from us — ``tokenize_EN``/``tokenize_ZH``/
    ``tokenize_pinyin`` each swallow their own exceptions and return ``[]``, so
    a normalizer hiccup on speakable text arrives here as zero tokens and is
    reported as unspeakable.  The engine sees the same zero tokens and 500s on
    the same input, so the 422 is the better answer, but the logged token count
    plus the ``Tokenization of ... failed`` warning the engine emits are what
    tell the two cases apart.

    ``fid`` is threaded in for one reason: these two warnings are the only
    request-scoped log lines this server writes outside the handler, and an
    unlabeled warning among four concurrent requests identifies none of them.
    """
    try:
        token_ids = runtime.model.tokenizer.texts_to_token_ids([text])
        # Length, not truthiness: token id 0 is the pad token ``_``, so a list
        # of ids is never a reliable "has tokens" test.
        token_count = sum(len(ids) for ids in token_ids)
    except Exception as exc:  # pre-flight, not the engine call
        logger.warning(
            "[{}] Tokenizer pre-flight failed ({}); letting the engine handle the text",
            fid,
            exc,
        )
        return None

    if token_count:
        return token_count

    logger.warning(
        "[{}] Text tokenizes to nothing (text_len={}, tokens=0): {!r}",
        fid,
        len(text),
        text[:REJECTED_TEXT_PREVIEW_CHARS],
    )
    raise HTTPException(
        status_code=422,
        detail=(
            "text contains nothing this engine can speak: LuxTTS keeps "
            "only ASCII letters, Chinese characters and <pinyin>/[tag] "
            "parts, and drops punctuation, digits, emoji and every other "
            "script (Cyrillic, Greek, Japanese, Korean, Arabic, ...).  "
            "Send at least one English or Chinese word."
        ),
    )


def _check_reference_was_transcribed(
    fid: str, encoded_prompt: object, prompt_duration: float
) -> None:
    """Reject a reference clip whose transcribable window holds no speech.

    LuxTTS conditions on the *transcription* of the reference clip (there is
    no ``reference_text`` field), and only the first ``prompt_duration``
    seconds of the clip reach Whisper — ``process_audio`` passes ``duration``
    straight to ``librosa.load``.  The predicted output length is scaled by
    ``prompt_features_len / prompt_tokens_len``
    (``zipvoice/models/zipvoice.py:forward_text_inference_ratio_duration``),
    so a transcript the tokenizer keeps nothing of divides by zero, the int64
    cast of the result is garbage, and the request dies with something like
    ``upper bound and lower bound inconsistent with step sign`` (500).  The
    clip is the client's, so say 400 and name the window it can act on.

    Necessary, not sufficient: Whisper hallucinates text on silence and music
    ("Thank you." is the canonical output), so a clip with no speech in it can
    clear this check with a plausible transcript and yield audio that is not
    the speaker.  That is a bad clone, not an error, and no check here can
    catch it — a clean spoken reference is the only reliable input.

    Fail-open like the text pre-flight: every other entry of the encode dict
    is a tensor, so an engine change that makes ``prompt_tokens`` one too must
    not turn a valid request into a 500 through this guard.

    Like the text pre-flight, this one takes the request's ``fid`` so its
    warning names the request that provoked it.
    """
    try:
        prompt_tokens = (
            encoded_prompt.get("prompt_tokens")
            if isinstance(encoded_prompt, dict)
            else None
        )
        no_prompt_tokens = prompt_tokens is not None and all(
            len(row) == 0 for row in prompt_tokens
        )
    except Exception as exc:  # pre-flight, not the engine call
        logger.warning(
            "[{}] Prompt-token pre-flight failed ({}); letting the engine proceed",
            fid,
            exc,
        )
        return

    if not no_prompt_tokens:
        return

    raise HTTPException(
        status_code=400,
        detail=(
            "reference audio contains no recognizable speech in its first "
            f"{prompt_duration:g} s: the engine transcribes only that window "
            "with Whisper and conditions on the transcript, so silence, "
            "music, or speech other than English / Chinese cannot be cloned.  "
            "Start the clip with speech, or raise prompt_duration."
        ),
    )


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
# Main (for running directly: python server_luxTTS.py)
# ---------------------------------------------------------------------------

# Read at import time like every other knob, not inside `__main__`: a bad
# port names itself (issue #100) instead of dying in bare int() after
# `import uvicorn` already failed for an unrelated reason.
PORT = parse_int_setting("LUX_TTS_PORT", default="7500")

if __name__ == "__main__":
    import uvicorn

    host = os.getenv("LUX_TTS_HOST", "0.0.0.0")
    logger.info("Starting LuxTTS REST API server on %s:%d", host, PORT)
    # Pass the app object directly instead of a module path string,
    # so this works regardless of how the file is invoked.
    uvicorn.run(app, host=host, port=PORT, log_level="info")
