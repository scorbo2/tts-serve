"""Stub of ``velvet_tts.controls`` for test machines without the real package.

``AVAILABLE`` is a faithful copy of the real tuple (velvet_tts 0.7.0,
``velvet_tts/controls/__init__.py``) *including its order*, because
``server_velvetVoice.py`` splits it into its ``emotion`` and ``gender`` enums
at import time: an emotion the real engine does not know would otherwise be
advertised at /capabilities, and one it does know would 422.  If upstream
changes the tuple, regenerate this stub and the capabilities snapshot.

The real module also exposes ``apply``, ``Control``, ``CODEC`` and (lazily,
through module ``__getattr__``) ``VoiceLibrary``; the server imports no other
name from it, so none are stubbed.  Importing the real module pulls torch,
which the server already does -- the point of reading the table at import time
rather than at request time.
"""

AVAILABLE = (
    "calm",
    "happy",
    "sad",
    "angry",
    "fearful",
    "surprise",
    "disgust",
    "male",
    "female",
)

CODEC = "Aratako/MioCodec-25Hz-24kHz"
