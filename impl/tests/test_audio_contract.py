"""Cross-server conformance tests for the output WAV encoder (issue #80).

Fifteen servers each carried their own copy of "``np.clip`` to [-1, 1], hand to
``soundfile``".  Twelve were byte-identical, IndexTTS's copy did not even clamp
(it clipped upstream in ``_to_float_mono``), and exactly one — Audio8 — had
learned that **a clip is not a sanitise**: ``np.clip(nan)`` is still ``nan``,
and libsndfile writes non-finite floats at digital full scale (measured on a GPU
box: ``nan`` -> ``-32768``, ``+inf`` -> ``+32767``).  A codec hiccup therefore
reached the client as a pair of maximum-volume clicks on fourteen servers and a
single one.

The encoder now lives once in ``tts_engine_common.audio`` (``numpy_to_wav_bytes``)
and each server converts its engine's output shape to a 1-D float numpy array
before calling it.  What is asserted once here, for every server:

* the name the server calls is *the* shared function (identity — a per-server
  copy is a copy that can drift, exactly as the 422 handler in
  ``test_error_contract`` proves), and the server actually calls it;
* no server writes a WAV file itself (``sf.write`` in a server module is a
  re-forked encoder, with this bug in it);
* a server may keep a shape adapter (dots.tts's tensor -> numpy hop), but such
  a ``*_to_wav_bytes`` helper must delegate to the shared encoder.

The encoder's own *behaviour* — the NaN/inf arithmetic and the PCM_16 round
trip — is tested against the real NumPy/libsndfile in
``tts-engine-common/tests/test_audio.py``, where the code lives.  This module
stays GPU-free and NumPy-free on purpose: it checks wiring, which is the half
that drifted.

A new server must be registered in ``SERVER_MODULES`` below;
``test_registeredServersCoverEveryImplServerScript`` fails the gap even when the
new server's own suite passes.
"""

import ast
import inspect
from pathlib import Path

import pytest
from _bootstrap import IMPL_DIR
from helpers import moduleCode
from tts_engine_common import numpy_to_wav_bytes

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
import server_voxcpm

SERVER_MODULES = [
    server_chatterbox,
    server_omnivoice,
    server_qwen3TTS,
    server_qwen3TTS_mlx,
    server_fasterQwen3TTS,
    server_dotsTTS,
    server_indexTTS,
    server_luxTTS,
    server_ming3TTS,
    server_ming3TTS_moe,
    server_voxcpm,
    server_breezeBlue,
    server_pocketTTS,
    server_audio8TTS,
    server_kittenTTS,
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
]


@pytest.fixture(params=SERVER_MODULES, ids=SERVER_IDS)
def server_module(request):
    """The server module under test."""
    return request.param


def _tree(server_module) -> ast.Module:
    return ast.parse(inspect.getsource(server_module))


def _wavEncoderDefs(server_module):
    """Every function in the module whose name claims to encode WAV bytes."""
    return [
        node
        for node in ast.walk(_tree(server_module))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.endswith("_to_wav_bytes")
    ]


def _calledNames(node) -> set:
    """Names of the plainly-called functions anywhere inside an AST node."""
    return {
        call.func.id
        for call in ast.walk(node)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
    }


# ---------------------------------------------------------------------------
# Registration: every impl/server_*.py is covered by this contract.
# ---------------------------------------------------------------------------


def test_registeredServersCoverEveryImplServerScript():
    # GIVEN the server scripts on disk,
    # THEN this contract's registry covers exactly those modules -- the same
    # trap test_language_contract / test_device_contract document.
    on_disk = sorted(path.stem for path in Path(IMPL_DIR).glob("server_*.py"))
    assert sorted(module.__name__ for module in SERVER_MODULES) == on_disk


# ---------------------------------------------------------------------------
# Wiring: the encoder the server calls is the shared one.
# ---------------------------------------------------------------------------


def test_serverImportsSharedEncoder(server_module):
    # GIVEN any server module,
    # THEN the name it encodes with is the one shared function -- not a copy,
    # and not a wrapper that forgot to delegate:
    assert getattr(server_module, "numpy_to_wav_bytes", None) is numpy_to_wav_bytes, (
        f"{server_module.__name__} must import numpy_to_wav_bytes from tts_engine_common"
    )


def test_serverCallsSharedEncoderFromItsOwnCode(server_module):
    # GIVEN the identity check above proves the name exists -- it could still be
    # dead weight next to a hand-rolled encoder,
    # THEN some code in the module must actually call it:
    assert "numpy_to_wav_bytes" in _calledNames(_tree(server_module)), (
        f"{server_module.__name__} imports the shared encoder but never calls it"
    )


def test_serverNeverWritesWavItself(server_module):
    # GIVEN an engine that wants its output encoded,
    # THEN the only way to encode it is the shared helper.  A server-side
    # ``sf.write`` is a re-forked encoder -- which is precisely how fourteen
    # servers ended up without a NaN guard.
    code = moduleCode(server_module)
    assert "sf.write(" not in code, f"{server_module.__name__} writes WAV by hand"
    assert "soundfile.write(" not in code, f"{server_module.__name__} writes WAV by hand"


def test_localWavHelperDelegatesToSharedEncoder(server_module):
    # GIVEN a server may legitimately keep a shape adapter (dots.tts converts a
    # CUDA tensor, and torch is not welcome in the shared package),
    # THEN any *_to_wav_bytes it keeps must route through the shared encoder
    # rather than reimplementing it under a familiar-looking name:
    for func in _wavEncoderDefs(server_module):
        assert "numpy_to_wav_bytes" in _calledNames(func), (
            f"{server_module.__name__}.{func.name} encodes audio itself instead "
            "of delegating to tts_engine_common.numpy_to_wav_bytes"
        )
