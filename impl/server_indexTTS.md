# Index-TTS

Quick stats:

- **Server script**: [server_indexTTS.py](server_indexTTS.py)
- **GitHub**: https://github.com/index-tts/index-tts
- **Sample rate**: 22.05 kHz
- **Notes**:
  - reference audio transcript not used. Conditions on the reference audio alone.
  - only the first 15s of reference audio are used.
  - `seed` is best-effort (the engine exposes no seed parameter)

## Installation

Index-TTS has no `pip install`. Start by cloning the GitHub repo:

```
git clone https://github.com/index-tts/index-tts.git
cd index-tts
```

Now use `uv` to install all dependencies (this creates a venv):

```
uv sync --all-extras
```

Now clone `tts-serve` here inside the index-tts directory, and install its dependencies:

```
source .venv/bin/activate
git clone https://github.com/scorbo2/tts-serve && cd tts-serve
pip install ./tts-engine-common fastapi uvicorn loguru soundfile
```

Start it up!

```
python impl/server_indexTTS.py
```

### Changing host

By default, `0.0.0.0` is used. To force a local-only server:

```
export INDEXTTS_HOST=127.0.0.1
python impl/server_indexTTS.py
```

### Changing port

By default, `7500` is used. To choose a different port:

```
export INDEXTTS_PORT=8500
python impl/server_indexTTS.py
```

### Enable the `emotion_text` parameter

`emotion_text` is an experimental feature and is disabled by default. To enable it:

```
export INDEXTTS_USE_QWEN_EMO=1
python impl/server_indexTTS.py
```

### Reduce VRAM usage

This engine supports an option (disabled by default) to lower VRAM usage. To enable:

```
export INDEXTTS_USE_BF16=1
python impl/server_indexTTS.py
```

### To use a local model path instead of huggingface

On first run, Index-TTS downloads from huggingface into `INDEXTTS_MODEL_DIR` (default `checkpoints/`).
You can explicitly point to any local directory containing the needed model files to avoid
an internet connection:

```
export INDEXTTS_MODEL_DIR=/path/to/models/
python impl/server_indexTTS.py
```

### Run on a different device

By default the device is auto-selected (CUDA if available, otherwise XPU, MPS, or CPU). To force a specific device:

```
export INDEXTTS_DEVICE=cuda
python impl/server_indexTTS.py

export INDEXTTS_DEVICE=cpu
python impl/server_indexTTS.py

export INDEXTTS_DEVICE=xpu
python impl/server_indexTTS.py

export INDEXTTS_DEVICE=mps
python impl/server_indexTTS.py

export INDEXTTS_DEVICE=cuda:1
python impl/server_indexTTS.py
```

An indexed CUDA device (`cuda:1`) is accepted — a second GPU is addressable.
Leaving `INDEXTTS_DEVICE` empty means the same thing as `auto`. A value that
names no device (`cuda:abc`, `tpu`) is a startup error naming
`INDEXTTS_DEVICE`, and an index this box does not have is refused when the
model loads — before any weights are read, not partway through the load.

## Emotion control

IndexTTS has more emotion inputs than any other server here, and **at most one
of them may be set per request**: the engine mixes emotion from a single
source, so a second one would be silently discarded — which the request model
rejects with a `422` rather than pretending to honour.

| Field | What it is | Notes |
| --- | --- | --- |
| `emotion_audio_base64` | A **second** clip whose *emotion* to adopt | The voice still comes from `audio_base64`; this clip contributes delivery only |
| `emotion_vector` | Exactly 8 floats, each in `[0.0, 1.0]` | Component order `[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]` — the same names `/capabilities` publishes as `item_labels`, so a client can label sliders without hard-coding them |
| `emotion_text` | Free text describing the desired emotion | Experimental: needs the server started with `INDEXTTS_USE_QWEN_EMO=1` (loads the QwenEmotion model), otherwise the request is a `400` |

`emotion_alpha` (default `1.0`, range `[0.0, 1.0]`) is the strength knob, and it
means two different things depending on which source you used — with
`emotion_audio_base64` it *blends*: `0.0` keeps the speaker's own emotion, `1.0`
fully adopts the clip's. With `emotion_vector` / `emotion_text` it *scales* the
resulting vector (`1.0` = full strength).

Separately, `duration_factor` (default `1.0`, range `0.1`–`3.0`) is an output
**length** control rather than an emotion one: `>1` stretches the utterance,
`<1` compresses it. Combine freely with any single emotion source.


