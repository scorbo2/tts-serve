"""
FastAPI REST server for VelvetVoice (github.com/ysharma3501/VelvetVoice).

VelvetVoice is a lightweight one-step flow-matching TTS stack built on
Pocket-TTS: a 7M ("mini") or 18M ("small") speech LM over a MioCodec
tokenizer, with a LavaSR enhancer that upsamples to 48 kHz whenever the codec
is "48k".  The engine reports 60x-600x realtime on GPU and 2x-20x on CPU.

The voice comes from exactly one of four places (the schema refuses a request
carrying two, so there is no precedence to remember):
  1. ``audio_base64``      -- a reference clip, cloned zero-shot;
  2. ``voice_description`` -- a written description ("a gruff old sailor"),
                             handed to the engine's voice generator, which
                             retrieves the closest reference in its own
                             library, edits that embedding, and clones the
                             result;
  3. ``voice``             -- one of the model bundle's preset voices;
  4. neither               -- the bundle's default voice ("alba").
Only one source per request (422 for two): the engine hands ``use_voice()`` a
single argument, so two sources is ambiguous rather than additive.

The engine's voice-shaping controls (``emotion``, ``emotion_strength``,
``gender``, ``gender_strength``, ``speed``, ``pitch``) belong to
``voice_description`` and to no other source: ``velvet_tts`` reads them only
while building a described voice (velvet_tts/controls/search.py).  A request
carrying one without a description is therefore a 422, never a knob that was
quietly ignored -- and a preset or a cloned clip stays exactly what it is.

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

Two more of the engine's features are exposed here: ``normalize_text`` runs
the engine's neural text normalizer (a llama.cpp GGUF) over the request text
first, and ``voice_description`` uses the text-prompted voice generator
(``velvet.generate_voice()``).  Which of the two this process can honour is
decided by ``VELVET_VOICE_LOAD_MODE`` at startup: asking a server that loaded
only the backbone for either is a 422 naming the load mode, never the engine's
RuntimeError arriving as a 500.

Note what ``load_mode`` does *not* cover: the voice generator's own retriever
(``ibm-granite/granite-embedding-small-english-r2``) and decoder
(``Aratako/MioCodec-25Hz-24kHz``) are cached lazily *inside* ``generate_voice``
(velvet_tts/controls/search.py), so even with ``load_mode=all`` the first
``voice_description`` request on a fresh box pulls a few hundred further
megabytes inside the request.  This server deliberately does not pre-warm them:
pre-warming would charge every deployment for RAM only described voices need.
The hazard is written up in server_velvetVoice.md instead.

``seed`` is meaningful and reproducible: the engine seeds its own sampler from
the seed argument it is handed (velvet_tts/_runtime.py), so the same seed,
text and voice give identical audio.  Measured bit-identical on CUDA.

Model weights are downloaded from HuggingFace (YatharthS/VelvetVoice) into a
local cache directory on first start; after that the server runs fully
offline.

Configuration (environment variables):
    VELVET_VOICE_DEVICE      Device to load the model on: 'auto', 'cpu', 'cuda'
                            or 'cuda:<index>'.  Default: cuda.  The engine
                            honors an ordinal (it builds torch.device(device)
                            and keeps .index), so 'cuda:1' addresses the second
                            GPU.  'auto' is the engine's own choice: CUDA when
                            available, else CPU.  An unavailable device is a
                            startup error, never a silent fallback -- unlike
                            LuxTTS, this engine does not resolve one itself.
    VELVET_VOICE_BUNDLE      Model bundle: 'small' (18M) or 'mini' (7M).
                            Default: small
    VELVET_VOICE_CODEC       Output codec: '48k' (LavaSR-enhanced, 48000 Hz) or
                            '24k' (native, 24000 Hz and slightly faster).
                            Default: 48k
    VELVET_VOICE_FLOW_GAIN   Conditioning gain baked into the flow network;
                            the engine's README suggests 0.8-1.2.
                            Default: 1.1
    VELVET_VOICE_LOAD_MODE  What the engine loads: 'all' (default), 'tts'
                            (backbone only: normalize_text and
                            voice_description are then refused with a 422),
                            'normalizer', or 'voice_gen'.  Default: all
    VELVET_VOICE_CACHE_DIR   Where the engine caches its HuggingFace download.
                            Relative paths resolve against the server's working
                            directory.  Default: velvet_models
    VELVET_VOICE_HOST        Bind host for `python server_velvetVoice.py`.
                            Default: 0.0.0.0
    VELVET_VOICE_PORT        Bind port for `python server_velvetVoice.py`.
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
from velvet_tts.controls import AVAILABLE as ENGINE_VOICE_CONTROLS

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
DEVICE_ENV = "VELVET_VOICE_DEVICE"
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


def _float_setting(env_var: str, default: str) -> float:
    """Read one numeric env var, or raise a message that names it.

    Bare ``float(...)`` raises "could not convert string to float: 'abc'":
    true, but it names the value and not the variable -- the variable only
    reaches the operator because the traceback happens to echo the source line,
    which is not something to rely on.  Every other config rejection here
    (_validate_config, ``parse_device``) names its env var in the message
    itself, so this keeps "one line tells you which knob you mistyped" true.

    Module-private on purpose: this is the server's only numeric knob.  When a
    second one shows up (LuxTTS's ``LUX_TTS_THREADS`` is the candidate), the
    helper moves to ``tts_engine_common`` beside ``parse_device`` rather than
    being copied.
    """
    raw = os.getenv(env_var, default)
    try:
        return float(raw.strip())
    except ValueError:
        raise ValueError(f"{env_var} must be a number, got {raw!r}") from None


BUNDLE = os.getenv("VELVET_VOICE_BUNDLE", "small")
CODEC = os.getenv("VELVET_VOICE_CODEC", "48k")
FLOW_GAIN = _float_setting("VELVET_VOICE_FLOW_GAIN", "1.1")
CACHE_DIR = os.getenv("VELVET_VOICE_CACHE_DIR", "velvet_models")
LOAD_MODE = os.getenv("VELVET_VOICE_LOAD_MODE", "all").strip().lower()

# The engine's own vocabulary for the knobs above (VelvetVoice.__init__
# and load_model); copied here so a typo fails at startup, not after a
# several-hundred-megabyte download.
BUNDLES = ("small", "mini")
CODECS = ("48k", "24k")
LOAD_MODES = ("all", "tts", "normalizer", "voice_gen")


def _validate_config() -> None:
    """Fail fast on bad configuration instead of partway through a download."""
    if BUNDLE not in BUNDLES:
        raise ValueError(f"VELVET_VOICE_BUNDLE must be one of {BUNDLES}, got {BUNDLE!r}")
    if CODEC not in CODECS:
        raise ValueError(f"VELVET_VOICE_CODEC must be one of {CODECS}, got {CODEC!r}")
    if not math.isfinite(FLOW_GAIN) or FLOW_GAIN <= 0:
        raise ValueError(f"VELVET_VOICE_FLOW_GAIN must be finite and positive, got {FLOW_GAIN}")
    if LOAD_MODE not in LOAD_MODES:
        raise ValueError(
            f"VELVET_VOICE_LOAD_MODE must be one of {LOAD_MODES}, got {LOAD_MODE!r}"
        )
    if not CACHE_DIR.strip():
        raise ValueError("VELVET_VOICE_CACHE_DIR must not be empty")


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

# Which request fields this process can honour, derived from load_mode so a
# request is refused at the boundary instead of by the engine's RuntimeError.
# 'voice_gen' loads the retriever *and* the backbone, 'normalizer' the GGUF and
# the backbone, and 'tts' the backbone alone (velvet_tts/pipeline.py).
NORMALIZER_LOADED = LOAD_MODE in ("all", "normalizer")
VOICE_GENERATOR_LOADED = LOAD_MODE in ("all", "voice_gen")

# The engine's control vocabulary (velvet_tts.controls.AVAILABLE) is one flat
# tuple of emotions *and* genders; the request schema splits it because
# ``emotion`` and ``gender`` are separate engine arguments, and it splits it
# from the engine's own tuple rather than from a copy so a control the engine
# does not know is never advertised here.  The genders are spelled male/female
# by the engine (controls/search.py refuses anything else), so they are here.
GENDERS = ("female", "male")
EMOTIONS = tuple(sorted(c for c in ENGINE_VOICE_CONTROLS if c not in GENDERS))

# Ranges from the engine's own information/character_creation.md.  The engine
# validates the control *names* and only bounds gender/emotion strength
# magnitudes -- speed=99 is accepted and sounds like it -- so this schema is
# the only thing holding the documented envelope.
SPEED_MIN, SPEED_MAX = 0.5, 1.5
PITCH_MIN, PITCH_MAX = -5.0, 5.0
EMOTION_STRENGTH_MIN, EMOTION_STRENGTH_MAX = 0.0, 2.0
GENDER_STRENGTH_MIN, GENDER_STRENGTH_MAX = 0.0, 1.0

Emotion = Literal[EMOTIONS]
Gender = Literal[GENDERS]

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


# What a request asking for a component this process did not load is told, in
# the field description and in the 422: a boundary refusal that names the knob
# to change, not the engine's RuntimeError arriving as a 500.
NORMALIZER_UNAVAILABLE = (
    "normalize_text is unavailable on this server: it was started with a "
    "VELVET_VOICE_LOAD_MODE that does not load the text normalizer "
    "('all' or 'normalizer' do)"
)
VOICE_GENERATOR_UNAVAILABLE = (
    "voice_description is unavailable on this server: it was started with a "
    "VELVET_VOICE_LOAD_MODE that does not load the voice generator ('all' or "
    "'voice_gen' do); use `voice` or `audio_base64` instead"
)

# Import-time phrasing for the field descriptions, so /capabilities never
# advertises a knob this process would 422.
_NORMALIZER_NOTE = "" if NORMALIZER_LOADED else (
    "Unavailable on this instance (its VELVET_VOICE_LOAD_MODE excludes the "
    "normalizer).  "
)
_VOICE_GENERATOR_NOTE = "" if VOICE_GENERATOR_LOADED else (
    "Unavailable on this instance (its VELVET_VOICE_LOAD_MODE excludes the "
    "voice generator).  "
)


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
            "MP3/OGG/FLAC upload is a 400.  Omit to use `voice_description`, "
            "`voice`, or the bundle's default voice.  Mutually exclusive with "
            "both of those.  The engine uses no transcript, so there is no "
            "`reference_text` field."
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
            "what the bundle does offer.  Omit (together with `audio_base64` "
            "and `voice_description`) to use the default voice.  Mutually "
            "exclusive with both of those."
        ),
    )

    voice_description: str | None = Field(
        None,
        min_length=1,
        description=(
            "Spoken description of a voice to synthesize, e.g. 'a gruff old "
            "sailor'.  The engine retrieves the closest reference in its own "
            "voice library, edits that embedding, and clones the result.  "
            + _VOICE_GENERATOR_NOTE
            + "Mutually exclusive with `audio_base64` and `voice`; the only "
            "source the `emotion`/`gender`/`speed`/`pitch` controls apply to. "
            "The engine's own guidance: describe the character and its "
            "register, not the sentence to be spoken."
        ),
    )
    emotion: Emotion | None = Field(
        None,
        description=(
            "Emotional colour applied to a `voice_description` voice.  "
            + _VOICE_GENERATOR_NOTE + "Requires `voice_description`."
        ),
    )
    emotion_strength: float | None = Field(
        None,
        ge=EMOTION_STRENGTH_MIN,
        le=EMOTION_STRENGTH_MAX,
        description=(
            "Emotion intensity (engine: ~0.5 normal, 1-2 extreme, may affect "
            "timbre).  " + _VOICE_GENERATOR_NOTE + "Requires `emotion`."
        ),
    )
    gender: Gender | None = Field(
        None,
        description=(
            "Target vocal gender for a `voice_description` voice.  "
            + _VOICE_GENERATOR_NOTE + "Requires `voice_description`."
        ),
    )
    gender_strength: float | None = Field(
        None,
        ge=GENDER_STRENGTH_MIN,
        le=GENDER_STRENGTH_MAX,
        description=(
            "Gender adherence (engine: 1.0 for strict, lower for a blended or "
            "neutral voice).  " + _VOICE_GENERATOR_NOTE + "Requires `gender`."
        ),
    )
    speed: float | None = Field(
        None,
        ge=SPEED_MIN,
        le=SPEED_MAX,
        description=(
            "Speech-rate multiplier for a `voice_description` voice (higher is "
            "faster).  " + _VOICE_GENERATOR_NOTE
            + "Requires `voice_description`."
        ),
    )
    pitch: float | None = Field(
        None,
        ge=PITCH_MIN,
        le=PITCH_MAX,
        description=(
            "Pitch shift in semitones for a `voice_description` voice.  "
            + _VOICE_GENERATOR_NOTE + "Requires `voice_description`."
        ),
    )

    # --- engine-specific: text handling -----------------------------------
    normalize_text: bool = Field(
        False,
        description=(
            "Run the engine's neural text normalizer over `text` first.  "
            "Unneeded for ordinary sentences; it is what makes symbols, math "
            "and formatted text speak correctly (e.g. 'x in [-3, 5)' becomes "
            "'x is in the half-open interval from minus three to five').  "
            + _NORMALIZER_NOTE + "Costs about 0.4 s per request."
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

    @field_validator("voice_description")
    @classmethod
    def _check_voice_generator_loaded(cls, v: str | None) -> str | None:
        if v is not None and not VOICE_GENERATOR_LOADED:
            raise ValueError(VOICE_GENERATOR_UNAVAILABLE)
        return v

    @field_validator("normalize_text")
    @classmethod
    def _check_normalizer_loaded(cls, v: bool) -> bool:
        if v and not NORMALIZER_LOADED:
            raise ValueError(NORMALIZER_UNAVAILABLE)
        return v

    @model_validator(mode="after")
    def _voice_source_and_controls_are_coherent(self) -> "SynthesisRequest":
        # One voice source, or none (which means the bundle default).  Two is
        # ambiguous: the engine takes a single argument to use_voice(), so
        # refuse rather than hand back a voice the client did not ask for.
        sources = [
            name
            for name, given in (
                ("audio_base64", self.audio_base64 is not None),
                ("voice_description", self.voice_description is not None),
                ("voice", self.voice is not None),
            )
            if given
        ]
        if len(sources) > 1:
            raise ValueError(
                f"{', '.join(sources)} are mutually exclusive; send one voice source"
            )
        # Every voice-generator control is a no-op without a description to
        # apply it to -- the engine reads them only inside generate_voice().
        # Accepting and ignoring them would let a client believe its described
        # voice was angry when nothing in the request could have made it so.
        if self.emotion is not None and self.voice_description is None:
            raise ValueError("emotion requires voice_description")
        if self.emotion_strength is not None and self.emotion is None:
            raise ValueError("emotion_strength requires emotion")
        if self.gender is not None and self.voice_description is None:
            raise ValueError("gender requires voice_description")
        if self.gender_strength is not None and self.gender is None:
            raise ValueError("gender_strength requires gender")
        for name in ("speed", "pitch"):
            if getattr(self, name) is not None and self.voice_description is None:
                raise ValueError(f"{name} requires voice_description")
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
            "Optional: omit to use a described voice (`voice_description`), a "
            "`voice` preset, or the bundle's default voice.  The engine reads "
            "references with scipy.io.wavfile, so the container must be WAV. "
            " 3-40 s: the floor is the engine README's, the ceiling is its 512 "
            "slot KV budget (measured).  That budget is shared with the "
            "generated text, so a clip near the ceiling only supports short "
            "text.  No transcript is needed — there is no `reference_text` "
            "field."
        ),
    },
    # docs/02 no-support case (the LuxTTS/Pocket TTS precedent): the engine
    # has no language parameter at all, so the code is accepted but never
    # forwarded and there is nothing honest to advertise.  Which checkpoint
    # is loaded shows up in the `model` label instead.
    languages=None,
    overrides={
        "emotion": {"advanced": True},
        "emotion_strength": {"step": 0.1, "advanced": True},
        "gender": {"advanced": True},
        "gender_strength": {"step": 0.1, "advanced": True},
        "speed": {"step": 0.05, "advanced": True},
        "pitch": {"step": 0.5, "advanced": True},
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
        del _runtime.engine
        _runtime = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("Model unloaded and CUDA cache cleared.")


app = FastAPI(
    title="VelvetVoice API",
    description=(
        "REST API around VelvetVoice, a lightweight one-step flow-matching "
        "engine.  Send text with a reference clip, a written voice "
        "description, a preset voice name, or neither, and get back speech.  "
        "Synthesis requests are serialized (single shared model).  "
        "Machine-readable parameter metadata at GET /capabilities."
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
#
# Building a described voice lives inside the same section on purpose.  The
# engine's voice generator has no lock of its own anywhere in
# velvet_tts/controls/, and it drives process-wide cached SentenceTransformer
# and MioCodec instances (controls/search.py), so running it beside a
# generation would both race those models and overlap two GPU jobs -- which is
# the thing this lock exists to prevent.  The text normalizer, by contrast,
# owns a Lock (velvet_tts/text_normalizer/model_cpp.py) and stays outside it.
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
            "Loading {} (bundle={}, codec={}, flow_gain={}, device={}, "
            "load_mode={}; first run downloads from HuggingFace into {}) ...",
            MODEL_LABEL,
            BUNDLE,
            CODEC,
            FLOW_GAIN,
            DEVICE,
            LOAD_MODE,
            CACHE_DIR,
        )
        engine = VelvetVoice(
            load_mode=LOAD_MODE,
            bundle=BUNDLE,
            codec=CODEC,
            device=DEVICE,
            flow_gain=FLOW_GAIN,
            cache_dir=CACHE_DIR,
        )
        # The engine derives its rate from the same codec string this server
        # read at import time.  If an engine update ever changed that rule, the
        # advertised sample_rate and the returned audio would disagree and
        # every client would play the file at the wrong pitch -- so check it
        # here, loudly at startup, rather than in someone's app.
        if engine.tts.sample_rate != SAMPLE_RATE:
            raise RuntimeError(
                f"VELVET_VOICE_CODEC={CODEC!r} was expected to give "
                f"{SAMPLE_RATE} Hz but the engine reports "
                f"{engine.tts.sample_rate} Hz; update SAMPLE_RATE in this "
                "server rather than trusting /capabilities"
            )
        _runtime = VelvetVoiceRuntime(
            engine=engine,
            sample_rate=engine.tts.sample_rate,
            device=str(engine.tts.device),
            voices=_preset_voices(engine),
        )
        logger.info(
            "Model loaded: {} Hz, device {}, {} preset voices "
            "(normalizer={}, voice generator={}).",
            _runtime.sample_rate,
            _runtime.device,
            "unknown" if _runtime.voices is None else len(_runtime.voices),
            "loaded" if NORMALIZER_LOADED else "not loaded",
            "loaded" if VOICE_GENERATOR_LOADED else "not loaded",
        )
        if VOICE_GENERATOR_LOADED:
            logger.info(
                "Note: the voice generator's retriever and codec download "
                "several hundred MB on the first voice_description request "
                "(they are cached lazily inside the engine)."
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
    summary="Synthesize speech from text + reference clip, described or preset voice",
)
def synthesize(req: SynthesisRequest) -> SynthesisResponse:
    """
    Synthesize audio using the provided text plus a reference clip, a written
    voice description, a preset voice, or neither (the bundle's default voice).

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
    # silence means the bundle default.  `staged` and `described_voice` track
    # the two cases that own a file, so cleanup can never delete a path it did
    # not write.
    #
    # A described voice is chosen here but built inside the lock below: the
    # engine's voice generator is model work (shared cached retriever and
    # codec, no lock of its own), not disk I/O -- see _synthesis_lock.
    staged: str | None = None
    described_voice: str | None = None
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
    elif req.voice_description is not None:
        # Built under the lock, from the description; see _synthesis_lock.
        source = None
        source_label = f"described:{_preview(req.voice_description)}"
    else:
        source = DEFAULT_VOICE
        source_label = f"default:{DEFAULT_VOICE}"

    logger.info(
        "[{}] Synthesizing: seed={}, text_len={}, voice={}, normalize={}, "
        "lang={} (not forwarded)",
        fid,
        seed,
        len(req.text),
        source_label,
        req.normalize_text,
        req.language,
    )

    try:
        text = req.text
        if req.normalize_text:
            # Deliberately outside the synthesis lock and before t0: the
            # normalizer is a separate llama.cpp model that owns a Lock
            # (velvet_tts/text_normalizer/model_cpp.py), so it neither needs
            # the backbone to itself nor belongs in this request's RTF.
            text = _normalize_text(runtime, req.text, fid)

        t0 = time.perf_counter()

        with _synthesis_lock:
            if req.voice_description is not None:
                # Engine inference, so inside the lock (see the note on
                # _synthesis_lock): it hands back a WAV path that is then
                # cloned exactly like a client-supplied reference.
                described_voice = _make_described_voice(runtime, req, fid)
                source = described_voice
            # The engine signals every input problem it can see -- a clip past
            # its KV budget, a non-WAV container, non-finite samples, a text
            # that leaves no room to generate -- as ValueError.  Those are 400s
            # a client can act on; anything else stays a 500 below.
            try:
                runtime.engine.tts.use_voice(source)
            except (ValueError, FileNotFoundError) as exc:
                # The engine's own input refusals: a clip past its KV budget,
                # a non-finite sample, or a name that is neither a bundle
                # preset nor a file on disk.  FileNotFoundError is caught here
                # too because _voice_source() raises it rather than ValueError
                # when a name looks like a path -- which is reachable for a
                # voice this server could not check (runtime.voices is None).
                logger.warning("[{}] Engine refused the voice: {}", fid, exc)
                raise HTTPException(
                    status_code=400,
                    detail=f"The engine refused this voice source: {exc}",
                ) from exc
            try:
                result = runtime.engine.tts.generate([text], seed=seed)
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
        # The staged clip and the generated described voice are the only two
        # files this request owns; a preset name and the bundle default own
        # nothing, and cleanup_temp() swallows its own failures.
        if staged is not None:
            cleanup_temp(staged)
        if described_voice is not None:
            cleanup_temp(described_voice)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalize_text(runtime: VelvetVoiceRuntime, text: str, fid: str) -> str:
    """Run the engine's neural text normalizer over the request text."""
    t0 = time.perf_counter()
    normalized = runtime.engine.normalize(text)
    logger.info(
        "[{}] Text normalized in {:.2f} s: '{}' -> '{}'",
        fid,
        time.perf_counter() - t0,
        _preview(text),
        _preview(normalized),
    )
    return normalized


def _make_described_voice(
    runtime: VelvetVoiceRuntime, req: SynthesisRequest, fid: str
) -> str:
    """Materialize a described voice as a WAV the engine can then clone.

    The generator only hands back a path *after* saving the clip there, and a
    path is exactly what ``use_voice()`` wants, so a described voice is staged
    like a client-supplied one.  Named with the request id (this module mints
    no ids of its own) and deleted when the request finishes.  Only the
    controls the client actually sent are forwarded: the engine distinguishes
    "unset" from "set to the default" and passing None for all of them is not
    the same as passing none of them.
    """
    controls = {
        name: value
        for name, value in (
            ("emotion", req.emotion),
            ("emotion_strength", req.emotion_strength),
            ("gender", req.gender),
            ("gender_strength", req.gender_strength),
            ("speed", req.speed),
            ("pitch", req.pitch),
        )
        if value is not None
    }
    path = str(_TEMP_AUDIO_DIR / f"{fid}_voice.wav")
    logger.info(
        "[{}] Generating a described voice: description='{}', controls={}",
        fid,
        _preview(req.voice_description or ""),
        controls or "none",
    )
    runtime.engine.generate_voice(
        description=req.voice_description, save_path=path, **controls
    )
    return path


def _preview(value: str, limit: int = 60) -> str:
    """One-line, length-bounded view of client text, for the log."""
    text = " ".join(value.split())
    return text if len(text) <= limit else text[: limit - 1] + "\u2026"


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

    host = os.getenv("VELVET_VOICE_HOST", "0.0.0.0")
    port = int(os.getenv("VELVET_VOICE_PORT", "7500"))
    logger.info("Starting VelvetVoice REST API server on {}:{}", host, port)
    # Pass the app object directly instead of a module path string,
    # so this works regardless of how the file is invoked.
    uvicorn.run(app, host=host, port=port, log_level="info")