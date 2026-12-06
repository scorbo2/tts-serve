# VelvetVoice

Quick stats:

- **Server script**: [server_velvetVoice.py](server_velvetVoice.py)
- **GitHub**: https://github.com/ysharma3501/VelvetVoice
- **Sample rate**: 48 kHz with the default `48k` codec (LavaSR-enhanced),
  24 kHz with `VELVETVOICE_CODEC=24k` (the model's native rate, slightly
  faster). `/capabilities` reports whichever one the server was started with.
- **Notes**:
  - a **one-step flow-matching** stack on Pocket-TTS: an 18M ("small") or 7M
    ("mini") speech LM over a MioCodec tokenizer. The engine reports
    60x–600x realtime on GPU and 2x–20x on CPU; measured on an RTX 4070 the
    "small" bundle loads in about half a second and renders three seconds of
    audio in well under one.
  - the **voice** comes from, in order: `audio_base64` (a reference clip,
    cloned zero-shot), `voice` (one of the bundle's preset names), or the
    bundle's default voice `alba`. `audio_base64` and `voice` together are a
    `422`. `reference_audio` is therefore **optional** in capabilities.
  - reference audio is **WAV only**. Every other engine in the fleet sniffs
    its reference through soundfile/librosa and takes MP3, OGG and FLAC; this
    one hands the path straight to `scipy.io.wavfile.read`
    (`velvet_tts/_audio.py`), which decodes nothing else. A clip in another
    container is a `400` naming that, before it is staged. `/capabilities`
    advertises `formats: ["wav"]` for the same reason.
  - the reference window is **3–40 s**, enforced at both ends. The floor is
    the engine README's; the ceiling is measured: the engine encodes a
    reference into a 512-slot KV cache at roughly 12.6 slots/second and
    refuses a voice whose prefix plus 8 would overflow it, which puts the
    line between 40 s (502 slots, accepted) and 41 s (rejected).
  - **the reference and the text share that same 512-slot budget.** Before
    generating, the engine checks
    `reference_prefix + chunk_tokens + estimated_generation + 4 <= 512`
    (`velvet_tts/_runtime.py`), so a long clip is what makes an ordinary
    request overflow — measured with the "small" bundle: a 25 s clip handles
    twenty sentences, a 35 s clip only short ones, and a 40 s clip needs
    text of a dozen words. The preset voices are not free either: `alba`
    starts at 127 slots, `anna` at 155. An overflow is a `400` naming the
    shared budget, not a `500` — the engine's own advice ("increase
    capacity") is not something a REST client can act on, and this server
    does not expose `capacity`.
  - **no transcript needed** — there is no `reference_text` field (a request
    carrying one is a `422`). The engine conditions on the clip's audio alone.
  - one instance is **English only**. The checkpoint is
    `english_18m_2026-10` and the reference retriever is an English embedding
    model, so the API accepts any well-formed two-letter `language` code for
    consistency but does not forward it, and `/capabilities` advertises
    `languages: null` (the docs/02 no-support case, same as
    LuxTTS/Pocket TTS/Breeze).
  - `seed` is meaningful and **reproducible**: the engine seeds its own sampler
    from the seed argument it is handed (`velvet_tts/_runtime.py`), so the same
    seed, text and voice give identical audio. Verified bit-identical on CUDA.
  - long text is fine *on its own*. The engine splits it into sentences and
    generates them in batches; a 180-sentence input produced ~5 minutes of
    audio in one request against a preset voice. See the budget note above
    for what happens when a long clip and long text arrive together.
  - the preset voice list is **not** in `/capabilities`. The names live inside
    the downloaded bundle file (`tts_backbone/velvet_small.pt`), not in the
    installed package — the engine excludes its own `information/` directory
    from the wheel — so a committed enum would be a list that can drift from
    the checkpoint. Both bundles ship the same 27 names (`alba`, `anna`,
    `azelma`, `bill_boerst`, `caro_davy`, `charles`, `cosette`, `daan`,
    `eponine`, `estelle`, `eve`, `fantine`, `george`, `giovanni`, `jane`,
    `javert`, `jean`, `juergen`, `lola`, `marius`, `mary`, `michael`, `paul`,
    `peter_yearsley`, `rafael`, `stuart_bell`, `vera`). An unknown name is a
    `400` that lists what the bundle does offer.

## Not exposed by this server

The engine has two features behind its `load_mode` argument that this server
leaves alone, because both mean loading an extra model into every deployment
and this server runs the engine's own low-memory configuration
(`load_mode="tts"`):

- **neural text normalization** (`velvet.normalize()`, `gen(auto_normalize=...)`)
  — a llama.cpp GGUF that rewrites symbols and notation before synthesis.
  Needs `load_mode="all"` or `"normalizer"`.
- **text-prompted voice generation** (`velvet.generate_voice()`) — builds a
  new voice from a written description. Needs `load_mode="all"` or
  `"voice_gen"`, plus the sentence-transformers retriever and MioCodec.

If you want either, the change is local: pass a different `load_mode` in
`_get_runtime()` and wire the call. Everything else about the server stays.

## Installation

VelvetVoice is **not on PyPI**, so it comes from git:

```
python3 -m venv .venv
source .venv/bin/activate
pip install git+https://github.com/ysharma3501/VelvetVoice.git
```

That pulls torch, `pocket-tts`, `miocodec`, `vocos`, `pedalboard` and
`sentence-transformers`, plus a per-platform `llama-cpp-python` wheel (only
needed for the text normalizer, but declared unconditionally).

Then clone `tts-serve` and install its shared layer plus the server deps:

```
git clone https://github.com/scorbo2/tts-serve
cd tts-serve
pip install ./tts-engine-common fastapi uvicorn loguru soundfile
```

Start it up:

```
python impl/server_velvetVoice.py
```

The bundle is downloaded from HuggingFace (`YatharthS/VelvetVoice`,
`tts_backbone/velvet_small.pt`) into `./velvet_models` on first start — about
500 MB for "small". After that the server runs fully offline.

### Alternative: from a local VelvetVoice git checkout (uv)

```
git clone https://github.com/ysharma3501/VelvetVoice.git   # next to tts-serve
python3 tools/serve.py velvetvoice                         # syncs, then starts
```

The env is `envs/velvetvoice/`; see
[docs/04-engine-environments.md](../docs/04-engine-environments.md). Both
VelvetVoice and `tts-engine-common` are installed editable, so a `git pull` in
either takes effect on the next server start.

### Changing host

By default, `0.0.0.0` is used. To force a local-only server:

```
export VELVETVOICE_HOST=127.0.0.1
python impl/server_velvetVoice.py
```

### Changing port

By default, `7500` is used. To choose a different port:

```
export VELVETVOICE_PORT=8500
python impl/server_velvetVoice.py
```

### Choosing a GPU

Unlike LuxTTS, this engine really does address an ordinal — it builds
`torch.device(device)` and keeps `.index` — so:

```
export VELVETVOICE_DEVICE=cuda:1
python impl/server_velvetVoice.py
```

`auto` is also accepted and means the engine's own choice (CUDA when there is
one, else CPU). `mps` and `xpu` are not: the engine rejects any device whose
type is not `cpu` or `cuda`. There is **no silent fallback** here — an
unavailable `cuda` is a startup error, not a quiet move to CPU.

### Small vs mini, and 48 kHz vs 24 kHz

```
export VELVETVOICE_BUNDLE=mini    # 7M instead of 18M: lower quality, less RAM
export VELVETVOICE_CODEC=24k      # skip the LavaSR enhancer: 24 kHz, a bit faster
python impl/server_velvetVoice.py
```

`VELVETVOICE_FLOW_GAIN` (default `1.1`) is the conditioning gain baked into
the flow network at load time; the engine's README suggests `0.8`–`1.2` and
notes that higher can be more creative.

### Where the download goes

`VELVETVOICE_CACHE_DIR` (default `velvet_models`) is resolved against the
server's working directory, so start the server from wherever you want the
~500 MB bundle to land.

## Concurrency

Synthesis is serialized behind a server-side lock. `use_voice()` replaces the
engine's conditioned voice and **discards its CUDA-graph/KV runtimes**;
`generate()` then reads both. The engine serializes each of those calls with a
lock of its own, but that is not the same thing as making the *pair* atomic —
two overlapping requests would otherwise switch each other's voice
mid-generation.