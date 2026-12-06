"""Stub for the ``velvet_tts`` package (test machines only).

The server imports only the ``VelvetVoice`` class: every constant it needs at
import time comes from its own environment configuration (bundle, codec,
flow gain), and the preset voice names live inside the *downloaded* bundle
file rather than the installed package, so there is nothing faithful to copy
here.  Model loading is never exercised in the tests.
"""


class VelvetVoice:
    """Placeholder — real model loading is never exercised in the tests."""

    def __init__(self, *args, **kwargs):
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