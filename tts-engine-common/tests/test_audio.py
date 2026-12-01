"""Tests for ``tts_engine_common.audio`` (issue #80).

The shared output encoder that replaced fifteen copies of "``np.clip`` to
[-1, 1], hand to ``soundfile``".  Only one of those copies had learned the
reason this module exists: a clip is not a sanitise — ``np.clip(nan)`` is still
``nan``, and libsndfile writes non-finite floats at digital full scale.

Two kinds of test live here:

* the **arithmetic and the round trip**, which need real NumPy and a real
  libsndfile.  The GPU-free suites run with an import-only ``numpy``/
  ``soundfile`` stub whose ``read``/``write`` raise, so those tests stand down
  when they are handed a stub instead of the real thing (they run for real on a
  GPU box, which is the only place the codec can produce a NaN anyway).
* the **import contract**, which needs nothing at all: this package must stay
  importable on a box with neither NumPy nor soundfile installed (docs/01 D7),
  which is why the encoder imports them inside the function bodies.  A
  subprocess probe proves it — in-process, another suite may already have
  imported them.

The per-server wiring (does every server actually call this instead of writing
its own WAV) is ``impl/tests/test_audio_contract.py``.
"""

import ast
import inspect
import io
import os
import subprocess
import sys

import pytest

import tts_engine_common.audio as audio
from tts_engine_common import FULL_SCALE, numpy_to_wav_bytes, sanitize_audio_samples

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(audio.__file__)))

SAMPLE_RATE = 24000


def _realAudioLibraries():
    """Return ``(numpy, soundfile)``, skipping when either is missing or stubbed.

    The ``impl/tests/stubs`` stand-ins satisfy ``import numpy`` on a bare dev
    box, and a cross-suite run puts them on ``sys.path`` — so "it imported"
    does not mean the test can encode anything.
    """
    try:
        import numpy
        import soundfile
    except ImportError:
        pytest.skip("the WAV encoder needs NumPy + soundfile installed")
    for module in (numpy, soundfile):
        if "stubs" in (getattr(module, "__file__", "") or "").split(os.sep):
            pytest.skip("the WAV encoder needs real NumPy + libsndfile, not the import-only stubs")
    return numpy, soundfile


# ---------------------------------------------------------------------------
# The sanitise itself: what a plain clip let through.
# ---------------------------------------------------------------------------


def test_sanitizeAudioSamples_withNaNAndInfinities_shouldReplaceNaNWithSilenceAndInfinitiesWithFullScale():
    # GIVEN a codec that produced every flavour of non-finite sample:
    numpy, _ = _realAudioLibraries()
    samples = numpy.array([float("nan"), float("inf"), float("-inf")])

    # WHEN the encoder sanitises them,
    sanitized = sanitize_audio_samples(samples)

    # THEN NaN is silence (the loudest thing in the file must never be a bug)
    # and the infinities land on the rails the format can actually hold:
    assert sanitized[0] == pytest.approx(0.0), "NaN must become silence, not full scale"
    assert sanitized[1] == pytest.approx(FULL_SCALE)
    assert sanitized[2] == pytest.approx(-FULL_SCALE)
    assert bool(numpy.isfinite(sanitized).all())


def test_sanitizeAudioSamples_withOutOfRangeFiniteSamples_shouldClampNotWrap():
    # GIVEN finite samples that over- and under-shoot the PCM_16 window (what a
    # hot gain or an overflowing codec produces):
    numpy, _ = _realAudioLibraries()
    samples = numpy.array([2.0, -3.0, FULL_SCALE, -FULL_SCALE, 0.5, -0.5])

    # WHEN they are sanitised,
    sanitized = sanitize_audio_samples(samples)

    # THEN the window is respected and anything already legal is untouched --
    # libsndfile's own behaviour for out-of-range floats (saturate vs. wrap) is
    # whichever version is installed, so the server decides, not the wheel:
    assert sanitized[0] == pytest.approx(FULL_SCALE)
    assert sanitized[1] == pytest.approx(-FULL_SCALE)
    assert [float(v) for v in sanitized[2:]] == [1.0, -1.0, 0.5, -0.5]


# ---------------------------------------------------------------------------
# The encode path, measured end to end.
# ---------------------------------------------------------------------------


def test_numpyToWavBytes_withNonFiniteSamples_shouldRoundTripAsSilenceRatherThanFullScale():
    # GIVEN a waveform that left the model's decode non-finite.  The old
    # bare-clip encoder shipped exactly these bytes to the client, and
    # libsndfile turned the NaN into -32768 (measured on a GPU box).
    numpy, soundfile = _realAudioLibraries()
    samples = numpy.array([float("nan"), float("inf"), float("-inf"), 2.0, -3.0, 0.5])

    # WHEN it is encoded,
    encoded = numpy_to_wav_bytes(samples, SAMPLE_RATE)

    # THEN it reads back as a PCM_16 WAV at the requested rate, finite and in
    # range, with the NaN replaced by silence rather than full scale:
    reloaded, rate = soundfile.read(io.BytesIO(encoded))
    assert rate == SAMPLE_RATE
    assert float(reloaded[0]) == pytest.approx(0.0, abs=1e-4), (
        "NaN must become silence, not the loudest sample the format can hold"
    )
    assert all(abs(float(sample)) <= 1.0 for sample in reloaded)


def test_numpyToWavBytes_withSpeechRangeSamples_shouldRoundTripPcm16AtRequestedRate():
    # GIVEN an ordinary quiet waveform:
    numpy, soundfile = _realAudioLibraries()
    samples = 0.25 * numpy.sin(2 * numpy.pi * 440 * numpy.arange(1024) / SAMPLE_RATE)

    # WHEN it is encoded,
    encoded = numpy_to_wav_bytes(samples, SAMPLE_RATE)

    # THEN the audio survives the trip (nothing in the sanitise touches a
    # legal sample) and the header carries the rate the response will claim:
    reloaded, rate = soundfile.read(io.BytesIO(encoded))
    assert rate == SAMPLE_RATE
    assert len(reloaded) == len(samples)
    assert numpy.allclose(numpy.asarray(reloaded), samples, atol=1 / 32768)


# ---------------------------------------------------------------------------
# The import contract (D7): numpy/soundfile may not be needed to import us.
# ---------------------------------------------------------------------------


_PROBE = """
import sys


class _Blocked:
    def find_spec(self, name, path=None, target=None):
        if name in ("numpy", "soundfile"):
            raise ImportError(f"probe: {name} is deliberately unavailable")
        return None


sys.meta_path.insert(0, _Blocked())
import tts_engine_common
import tts_engine_common.audio
print("imported")
"""


def test_importingSharedEncoder_withNoNumpyAndNoSoundfile_shouldSucceed():
    # GIVEN an interpreter where importing numpy or soundfile is an error (a
    # CPU-only dev box, and the pinned test env),
    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        env={**os.environ, "PYTHONPATH": SRC_DIR},
        capture_output=True,
        text=True,
    )

    # THEN the package still imports: the encoder defers both libraries into its
    # function bodies, so D7's "installs light, imports anywhere" survives the
    # hoist -- the server that actually synthesises is the one that needs them.
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "imported"


def test_audioModule_declaresNoTopLevelNumpyOrSoundfileImport():
    # GIVEN the module's top-level import statements only (the deferred ones
    # live inside function bodies, which this deliberately does not walk --
    # and the TYPE_CHECKING numpy annotation is erased at runtime),
    topLevel = set()
    for node in ast.parse(inspect.getsource(audio)).body:
        if isinstance(node, ast.Import):
            topLevel.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            topLevel.add(node.module)

    # THEN neither heavy library is imported at module scope (the deferred
    # imports are inside functions, which this deliberately does not walk):
    assert "numpy" not in topLevel
    assert "soundfile" not in topLevel
