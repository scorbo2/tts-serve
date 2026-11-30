# Ming 3 TTS (0.5b dense)

[Ming-3.0-tts](https://github.com/inclusionAI/Ming-3.0-tts) is a
general-audio-generation model family from Ant Group's inclusionAI lab. It
ships **two checkpoints with two separate Python stacks**, so tts-serve has a
server for each:

- this document covers the **0.5b dense** checkpoint (`ming_tts.MingTTS`);
- the 7.9B-total / 1.3B-active MoE (engine name "tiny") has its own server:
  [Ming 3 TTS (MoE)](server_ming3TTS_moe.md).

The two stacks pin conflicting dependencies (torch 2.6.0 vs 2.7.1+cu118,
x-transformers 2.9.2 vs 2.7.4, Python 3.11 vs 3.10.15 — only
`transformers==4.46.3` is common to both), so **do not install both in one
environment** — one venv/conda env per server.

Quick stats:

- **Server script**: [server_ming3TTS.py](server_ming3TTS.py)
- **GitHub**: https://github.com/inclusionAI/Ming-3.0-tts
- **Sample rate**: 44.1 kHz (the released 0.5b checkpoint's audio-VAE rate)
- **Default model**: `inclusionAI/Ming-3.0-tts-0.5b` (~3 GB, not gated on
  HuggingFace)
- **Watermarked**: no
- **Cloning modes**: zero-shot. With `reference_text` the clone is
  **in-context** (the reference clip's acoustic continuation *and* its
  speaker embedding condition the output — closest match). Without it the
  server transparently falls back to **speaker-embedding-only** cloning
  (timbre closer, prosody freer) — the same convention as Qwen3-TTS, so
  omitting the transcript is a mode switch, not an error.
- **Languages**: `zh, en, ja, ko, de, fr, es` (two-letter codes, sent to
  the engine verbatim — unlike the Qwen3-TTS servers there is no
  name-mapping table). No `auto`: the engine's TTS task has no
  auto-detection sentinel.
- **Paralinguistic tags**: inline tags work in `text` — `[Breathing]`,
  `[Cough]`, `[Sigh]`, `[Laughter]`, `[Surprise-ah]`, `[Surprise-oh]`,
  `[Dissatisfaction-hnn]`, `[Uhm]`, `[Confirmation-en]`, `[Question-ei]`,
  `[Question-ah]`, `[Question-en]`, `[Question-oh]`, `[Question-huh]`.

Not exposed (deliberate): the engine's other task modes — voice design from
text, built-in IP voices, emotion / speed / dialect control, podcast. This
server is a voice-cloning server.

## Installation

The engine ships as a plain git repo (no PyPI package), so the server needs
the repo root on `PYTHONPATH`. Set up an environment for it:

```
git clone https://github.com/inclusionAI/Ming-3.0-tts.git
cd Ming-3.0-tts
conda create -n ming-tts python=3.11 -y && conda activate ming-tts
pip install -r requirements.txt
pip install fastapi uvicorn loguru soundfile pynini
pip install ../path/to/tts-serve/tts-engine-common   # or: pip install -e ...
```

On a Blackwell card (RTX 50xx, RTX PRO Blackwell, B-series) the `torch` pin
in `requirements.txt` is wrong for your GPU and the server fails at the first
request rather than at install time — read
**Blackwell cards (sm_120)** below before starting it.

The 0.5b checkpoint (~3 GB) downloads from HuggingFace on first start. To
pre-fetch it and run offline:

```
huggingface-cli download inclusionAI/Ming-3.0-tts-0.5b \
    --local-dir /path/to/Ming-3.0-tts-0.5b
```

Start the server (note the `PYTHONPATH=.` — running the script without it
turns into an actionable startup error, not a stack trace):

```
cd Ming-3.0-tts
PYTHONPATH=. MING3_TTS_MODEL=/path/to/Ming-3.0-tts-0.5b \
    python /path/to/tts-serve/impl/server_ming3TTS.py
```

### Blackwell cards (sm_120): "no kernel image is available"

`requirements.txt` pins `torch==2.6.0`, which PyPI serves as the CUDA 12.4
build: kernels for sm_50 … sm_90 only. Upstream tests on H800/H20 (sm_90),
so nothing in the engine repo hints at the limit. Blackwell consumer and
workstation cards (RTX 5090, RTX PRO 4000/5000/6000) are **sm_120**, and the
datacenter B100/B200 are sm_100 — neither exists in that wheel.

The failure is late, which is what makes it misleading. Reserving memory and
copying weights need no device kernels, so the server starts, `GET /health`
answers 200, and the log reads `Model loaded successfully. Sample rate:
44100 Hz, device: cuda`. What fails is the first `POST /synthesize`: a 500
to the client, and in the server log

```
ERROR | __main__:synthesize:694 - Synthesis failed: CUDA error:
no kernel image is available for execution on the device
```

`torch.cuda.is_available()` stays `True` throughout, and the warning torch
prints on import (`NVIDIA … with CUDA capability sm_120 is not compatible
with the current PyTorch installation. The current PyTorch install supports
CUDA capabilities sm_50 … sm_90`) scrolls past somewhere in the model load.
One command settles it — the arch list has to contain `sm_120`:

```
python -c "import torch; print(torch.__version__, torch.cuda.get_arch_list())"
```

CUDA 12.8 is the first line carrying sm_120 kernels, so the fix is torch
>= 2.7.0 from the cu128 index. Only torch and torchaudio move —
`transformers==4.46.3`, `x_transformers==2.9.2` and the rest of the pins are
unchanged, and `pip check` stays clean:

```
pip install --upgrade torch==2.7.1+cu128 torchaudio==2.7.1+cu128 \
    --index-url https://download.pytorch.org/whl/cu128
```

```
Or the same thing inside `requirements.txt`, so a later `pip install -r` does
not silently undo it:

--extra-index-url https://download.pytorch.org/whl/cu128
torch==2.7.1+cu128
torchaudio==2.7.1+cu128
```

Three details that make this fussier than it looks:

- **Pin the local version.** `--extra-index-url` with a bare `torch==2.7.1`
  resolves PyPI's default wheel, which is the cu126 build — still no sm_120.
  (PyPI's `torch==2.7.1` pulls `nvidia-cuda-runtime-cu12==12.6.77`.)
- **The driver has to be >= 570.xx** (CUDA 12.8). Staying on 2.6.0/cu124 is
  not an escape: sm_120 hardware needs 12.8-era kernels either way.
- **Leave flash-attn commented out.** The wheel the engine README offers is
  `cu12torch2.6cxx11abiFALSE-cp310`, which matches nothing in this stack, and
  the engine's own config loader relaxes the `flash_attention_2` pins to SDPA
  when it is absent.

Measured (2026-11-30) on a 24 GB RTX PRO 4000 Blackwell with Python 3.12 and
`torch 2.7.1+cu128`: both cloning modes return audio, ~3.3 GB VRAM for the
loaded server, RTF 4.3 on the very first request (caches cold) and 0.41–0.44
warm.

Still broken on sm_120 after the pin change, and untested on this hardware:

- **Docker.** `docker/Dockerfile` starts from
  `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime` and sets
  `TORCH_CUDA_ARCH_LIST="8.0;9.0"`; it wants a cu128 base image and `12.0` in
  that list.
- **aarch64 / sm_121** (GB10, DGX Spark): a third index again, see
  `docs/04-engine-environments.md`, "The problem" (4).


## Voice cloning with `speak.py`

```bash
# In-context clone (best voice match): clip + its exact transcript
# (the text is a positional argument; --ref-audio-transcript is a path to a
# text file containing the transcript)
python tools/speak.py --server http://localhost:7500 \
  --ref-audio reference.wav \
  --ref-audio-transcript reference_transcript.txt \
  "Hello there, this is a test."

# Speaker-embedding-only clone: omit the transcript
python tools/speak.py --server http://localhost:7500 \
  --ref-audio reference.wav \
  "Hello there, this is a test."
```

A reference clip of at least 2 s is required; 3–10 s of clean speech is the
sweet spot.

## Configuration (environment variables)

| Variable | Default | Meaning |
| --- | --- | --- |
| `MING3_TTS_MODEL` | `inclusionAI/Ming-3.0-tts-0.5b` | Local checkpoint dir or HuggingFace id |
| `MING3_TTS_DEVICE` | `cuda` | `cuda`, `cuda:N`, `cpu`, or `mps` |
| `MING3_TTS_TEXT_NORMALIZATION` | `1` | Set `0` to skip the FST text normalizer (numbers/dates/units are then spoken as written) |
| `MING3_TTS_HOST` | `0.0.0.0` | Bind host for `python server_ming3TTS.py` |
| `MING3_TTS_PORT` | `7500` | Bind port |

### Device checks

`MING3_TTS_DEVICE` is validated in two steps, both before the checkpoint is
touched:

- **Grammar** at server start — only `cuda`, `cuda:N`, `cpu`, `mps` are
  devices at all. `cuda-ish`, `cuda:`, `tpu` or `mps:0` stop the launch with a
  message naming `MING3_TTS_DEVICE`.
- **Existence** when the model loads — `cuda` on a box without CUDA, or
  `cuda:9` on a one-GPU box, is refused there instead of downloading ~3 GB and
  failing while weights are placed.

`GET /capabilities` and `/health` keep echoing the *configured* string, so an
`auto`-style rewrite never shows up in the contract.

### Text normalization gotcha (`pynini`)

The engine's text normalizer builds FST grammars with `pynini`, which has no
universal wheel (conda-only on many platforms). If `pip install pynini`
fails on your box, start with `MING3_TTS_TEXT_NORMALIZATION=0` — everything
else runs fine, numbers just get read as written.

### VRAM

The checkpoint is ~3 GB of weights in bfloat16 plus the audio VAE. It fits
comfortably on ≥ 8 GB cards; 4 GB cards are tight (decode at 44.1 kHz may
OOM on long texts — try `MING3_TTS_DEVICE=cpu`, slow but functional, or
shorter texts).

## Reproducibility (`seed`)

`seed` is meaningful — the server re-seeds the whole pipeline (Python,
NumPy, PyTorch) inside the synthesis lock. But there is a caveat inherited
from the engine: **encoded reference prompts are cached in memory per
clip**, and the first request for a clip runs the VAE encoder (which
samples its posterior and consumes RNG) while later requests skip it.
Repeat (warm-cache) requests with the same seed therefore reproduce each
other exactly — but the very first (cold) request for a clip does *not*
reproduce against later ones: reproducing it requires a fresh server. Only
a **server restart** resets the prompt cache — wiping the staging directory
(`/tmp/ming3_tts_rest_api` on Linux) reclaims disk but leaves the
in-memory cache untouched. On CUDA, reproducibility is near-exact, not
bit-exact (non-deterministic kernels).

Because that cache is keyed by file path, reference clips are staged as
content-hashed (SHA-256) files that are **kept** on disk — repeat requests
for the same clip reuse the engine's cache. Wipe the staging directory to
reclaim space.

## Concurrency

Synthesis is serialized behind a server-side lock. The engine's `synthesize()`
mutates shared model state — the rope deltas on the backbone, plus the
path-keyed prompt-latent cache — and runs under `@torch.inference_mode()`,
which is thread-affine, so two requests in flight corrupt each other rather
than merely queueing. Seeding happens inside the same lock for the reason above
(a warm/cold cache split is only deterministic if nothing else consumes RNG
in between). Single-GPU throughput is the bottleneck regardless, so
serialization costs nothing a second thread would have bought.
