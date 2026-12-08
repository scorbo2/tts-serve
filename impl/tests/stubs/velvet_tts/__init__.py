"""Stub for the ``velvet_tts`` package (test machines only).

The server imports two names from the package: the ``VelvetVoice`` class here
and ``AVAILABLE`` from ``velvet_tts.controls`` (its own stub documents that
one).  Everything else the server needs at import time comes from its own
environment configuration (bundle, codec, flow gain, load mode), and
the preset voice names live inside the *downloaded* bundle file rather than
the installed package, so there is nothing faithful to copy for those here.

``__init__`` mirrors the real signature (velvet_tts 0.7.0,
``velvet_tts/pipeline.py``) including its ``load_mode`` default, because the
server validates the same value sets at import time and then passes them
straight through; the bodies still refuse to do anything, since model loading
is never exercised in the tests.
"""

BUNDLES = ("small", "mini")
LOAD_MODES = ("all", "tts", "normalizer", "voice_gen")
CODECS = ("48k", "24k")


class VelvetVoice:
    """Placeholder — real model loading is never exercised in the tests."""

    def __init__(
        self,
        load_mode: str = "all",
        bundle: str = "small",
        codec: str = "48k",
        device=None,
        batch_size: int = 1,
        flow_gain: float = 1.1,
        cpu_threads: int = 4,
        cache_dir: str = "./velvet_models",
    ):
        # The engine's own refusals, copied so a test that ever constructs
        # this one sees the same failures the real wrapper would raise.
        codec_clean = str(codec).lower().replace("hz", "")
        if codec_clean not in CODECS:
            raise ValueError("Codec must be '48k'/'48khz' or '24k'/'24khz'.")
        if load_mode not in LOAD_MODES:
            raise ValueError(f"load_mode must be one of {set(LOAD_MODES)}")
        if bundle not in BUNDLES:
            raise ValueError("Bundle must be 'small' or 'mini'.")
        raise NotImplementedError(
            "velvet_tts stub: VelvetVoice() is not available in tests"
        )

    @property
    def tts(self):
        raise NotImplementedError(
            "velvet_tts stub: model access is not available in tests"
        )

    def gen(self, *args, **kwargs):
        raise NotImplementedError("velvet_tts stub: gen() is not available in tests")

    def normalize(self, *args, **kwargs):
        raise NotImplementedError(
            "velvet_tts stub: normalize() is not available in tests"
        )

    def generate_voice(self, *args, **kwargs):
        raise NotImplementedError(
            "velvet_tts stub: generate_voice() is not available in tests"
        )