"""WAV encoding of generated audio — the one place a server turns samples into bytes.

Fifteen servers used to carry fifteen copies of "clip to [-1, 1], hand to
``soundfile``".  Only one of them (Audio8) had learned the hard way that a clip
is not a sanitise: ``np.clip(nan)`` is *still* ``nan``, and libsndfile writes a
non-finite float as digital full scale (measured on a GPU box: ``nan`` ->
``-32768``, ``+inf`` -> ``+32767``, ``1.5`` -> ``32767``).  A single NaN out of
a codec therefore shipped as a pair of maximum-volume clicks, and every other
server happily forwarded it.  Copy-paste fifteen times, fix once — this is the
hoist that replaces that (issue #80).

What stays per-server: the trip from whatever the engine hands back (a torch
tensor, an MLX array, an int16 (N, 1) buffer) to a 1-D float numpy array in
roughly [-1, 1].  That needs the engine's own libraries, which D7 keeps out of
this package, so each server converts first and then calls
:func:`numpy_to_wav_bytes`.

NumPy and soundfile are imported *inside* the functions, not at module import:
this package must stay importable on a CPU-only dev box with neither
installed (D7), and the servers never touch this code path until a real
synthesis is being answered.  Servers that call it declare them (``pip install
soundfile``, and numpy arrives with torch).
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    import numpy as np

__all__ = [
    "FULL_SCALE",
    "numpy_to_wav_bytes",
    "sanitize_audio_samples",
]

# Anything outside this window is not a sample, it is a bug (or a codec
# overflow) — and the ceiling of what PCM_16 can hold.
FULL_SCALE = 1.0


def sanitize_audio_samples(samples: "np.ndarray") -> "np.ndarray":
    """Return ``samples`` finite and inside ``[-FULL_SCALE, FULL_SCALE]``.

    NaN becomes silence and infinities become full scale, *before* the clamp:
    ``np.clip`` passes non-finite values straight through (``clip(nan)`` is
    ``nan``), and the WAV writer turns those into the loudest sample the
    format can hold.  The clamp is kept for out-of-range finite values because
    libsndfile's behaviour for those (saturation vs. wrap) is a property of
    whichever libsndfile is installed, not of this server — the client's audio
    should not depend on which wheel was pip-installed.
    """
    import numpy as np

    finite = np.nan_to_num(samples, nan=0.0, posinf=FULL_SCALE, neginf=-FULL_SCALE)
    return np.clip(finite, -FULL_SCALE, FULL_SCALE)


def numpy_to_wav_bytes(audio_array: "np.ndarray", sample_rate: int) -> bytes:
    """Encode a float waveform as 16-bit PCM WAV bytes (mono or interleaved).

    Sanitises first (see :func:`sanitize_audio_samples`), so a NaN or an
    overflow from the model's decoder arrives as silence or a clipped peak
    rather than full-scale digital noise.
    """
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(
        buffer,
        sanitize_audio_samples(audio_array),
        sample_rate,
        format="WAV",
        subtype="PCM_16",
    )
    return buffer.getvalue()
