"""Core vocabulary and small dependency-free helpers shared by every engine server."""

from __future__ import annotations

import base64
import math
import uuid

# The tts-serve release version: the one constant every /health endpoint
# reports and every FastAPI app metadata carries (the old per-server
# `version="0.x.y"` stamps that drifted between 0.1.0 and 0.3.0 and matched
# no release anyone could name are gone — this rules them all now).
# Bump it at the *start* of each release cycle, in the same commit that adds
# the README changelog placeholder; the final value must match the git tag
# (git tags carry no 'v' prefix: "1.4", not "v1.4").
# NOT the same thing as SCHEMA_VERSION below: this number changes on every
# release, backwards-compatible or not; SCHEMA_VERSION changes only when the
# client contract breaks.  See the version-bump skill (.agents/skills/) for
# the full workflow.
RELEASE_VERSION = "1.5"

# Bumped only for breaking changes to the capabilities document (see
# docs/01-server-generification.md, section 3.5).
# History: v2 (2026-09) — `language` contract solidified to two-letter codes
# with null/empty -> 'en' normalization (docs/02-language-handling.md).
SCHEMA_VERSION = 2

# The "common" parameter vocabulary: the field names a client application may
# assume exist by name when an engine advertises them. Anything outside this
# set is engine-specific and must be rendered generically from metadata.
#
# Note (design doc, open question Q1): reference_text is part of the common
# vocabulary but is *optional* — most voice cloners want a transcript of the
# reference clip, but some condition purely on the audio (Chatterbox) and
# simply omit the field. Clients must therefore only send it when the
# capabilities document advertises it.
CORE_FIELDS = frozenset({"text", "audio_base64", "reference_text", "language", "seed"})


# The request-payload valve every server puts on ``audio_base64`` (and on any
# other bulk audio field: IndexTTS's ``emotion_audio_base64`` shares it), in
# base64 *characters*.  One number for the whole fleet, deliberately: a client
# writes one upload path, not fifteen, and ``/capabilities`` publishes it as
# the field's ``max_length`` — derived from the Pydantic model (D4), so the
# machine-readable limit and the prose cannot disagree by living in different
# files.
#
# Say what it is in seconds with pcm_seconds_for_b64_chars() rather than typing
# a duration into a comment: fifteen hand-typed durations produced issue #84
# (ten of them wrong, up to 2.5x), and
# ``impl/tests/test_payload_cap_contract.py`` now does the division for every
# server's sentence.  Servers alias this name; none may re-type the literal.
MAX_AUDIO_B64_CHARS = 10_000_000


def new_request_id() -> str:
    """Mint the per-request correlation id (the ``fid`` in the response).

    Call this at *request entry* — first line of the endpoint handler — not
    while building the response (issue #82).  An id that comes into existence
    after the audio has been encoded cannot label the ``Synthesizing:`` line
    above it, so a server serving four concurrent clients had four unlabeled
    log blocks (FastAPI runs these sync handlers on a threadpool, so they
    interleave) and no way to tell a client whose request its 500 was.

    One id then serves all three jobs: it prefixes every log line the request
    writes, it is the ``fid`` in the response body, and it closes the detail
    of any 500 this handler raises.  In the log it is the *first* thing in the
    message — ``logger.info("[{}] Synthesizing: ...", fid, ...)`` — because a
    prefix is what a grep for one client's fid matches; the cross-server
    contract test pins that spelling for every server.
    """
    return str(uuid.uuid4())


def decode_base64(data: str) -> bytes:
    """Strictly decode base64; raises ValueError on malformed input."""
    # validate=True rejects non-alphabet characters, which the default lenient
    # mode would silently strip — a near-miss we'd rather 422 than guess at.
    return base64.b64decode(data, validate=True)


def pcm_seconds_for_b64_chars(
    b64_chars: int,
    sample_rate: int,
    *,
    channels: int = 1,
    bytes_per_sample: int = 2,
) -> float:
    """Seconds of uncompressed PCM that fit in a base64 request-body character cap.

    Every server caps ``audio_base64`` at the same number of *characters* and
    then documents, in a comment, how many seconds of audio that is — because
    "10,000,000 characters" tells whoever is sizing a client upload nothing.
    That conversion is one line of arithmetic, hand-typed into fifteen prose
    comments, and when someone finally did the division (issue #84) ten of the
    fifteen were wrong: eight promised "~5 min of 24 kHz audio" where the cap
    holds ~156 s, IndexTTS promised "~7 min" for 170 s, dots.tts promised
    "~2.5 min of 48 kHz" for 78 s.  A client that trusted them built payloads
    twice the size the server would accept and met a 422 on its first request.

    Base64 grows four characters per three bytes, so the decoded container is
    ``b64_chars * 3 / 4`` bytes; 16-bit mono PCM costs ``sample_rate * 2``
    bytes per second.  Use this instead of typing a duration into a comment,
    and leave the comment's arithmetic to
    ``impl/tests/test_payload_cap_contract.py`` to keep honest.

    This is the *uncompressed* reading: a FLAC/MP3/OGG upload hides far more
    seconds in the same characters, which is exactly why the character cap is
    only a payload sanity valve and the post-decode duration check (from
    ``MIN_PROMPT_DURATION_S`` upwards) is the real gate on clip length.
    """
    if b64_chars < 0:
        raise ValueError(f"b64_chars must be >= 0, got {b64_chars}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    if channels <= 0 or bytes_per_sample <= 0:
        raise ValueError(
            f"channels and bytes_per_sample must be > 0, "
            f"got {channels} and {bytes_per_sample}"
        )
    container_bytes = b64_chars * 3 / 4
    return container_bytes / (sample_rate * channels * bytes_per_sample)


def compute_rtf(time_used_s: float, num_samples: int, sample_rate: int) -> float | None:
    """Real-time factor: generation wall-time divided by audio duration.

    Returns None when the duration is zero or uncomputable, or when the result
    is not finite (degenerate inputs can produce inf; JSON cannot represent it,
    and the response model maps such values to null anyway).
    """
    if sample_rate <= 0 or num_samples <= 0:
        return None
    duration = num_samples / sample_rate
    if duration <= 0:
        return None
    rtf = time_used_s / duration
    if not math.isfinite(rtf):
        return None
    return rtf
