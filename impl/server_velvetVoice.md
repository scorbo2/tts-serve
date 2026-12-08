# VelvetVoice

Quick stats:

- **Server script**: [server_velvetVoice.py](server_velvetVoice.py)
- **GitHub**: https://github.com/ysharma3501/VelvetVoice
- **Sample rate**: 48 kHz with the default `48k` codec (LavaSR-enhanced),
  24 kHz with `VELVET_VOICE_CODEC=24k` (the model's native rate, slightly
  faster). `/capabilities` reports whichever one the server was started with.
- **Notes**:
  - a **one-step flow-matching** stack on Pocket-TTS: an 18M ("small") or 7M
    ("mini") speech LM over a MioCodec tokenizer. The engine reports
    60x–600x realtime on GPU and 2x–20x on CPU; measured on an RTX 4070 the
    "small" bundle loads in about half a second and renders three seconds of
    audio in well under one.
  - the **voice** comes from exactly one of: `audio_base64` (a reference clip,
    cloned zero-shot), `voice_description` (a *written* description, built by
    the engine's voice generator), `voice` (one of the bundle's preset names),
    or the bundle's default voice `alba`. Only one of the three per request —
    two is a `422` naming the pair. `reference_audio` is therefore **optional**
    in capabilities.
  - `emotion`/`gender`/`speed`/`pitch` apply to a `voice_description` voice and
    to nothing else; with any other source they are a `422`, never an ignored
    knob. See [Voice sources and their controls](#voice-sources-and-their-controls).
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

## Voice sources and their controls

`/synthesize` takes exactly one of `audio_base64`, `voice_description` or
`voice` (two of them is a `422` that names the pair — the engine hands
`use_voice()` a single argument, so a second source is ambiguous, not additive).
The three `emotion`/`gender`/`speed`/`pitch` control pairs belong to
`voice_description` **and to no other source**: `velvet_tts` reads them only
while building a described voice (`velvet_tts/controls/search.py`), so sending
`emotion` with a preset voice is a `422` rather than a knob that was quietly
ignored. A preset or a cloned clip is exactly what it is.

| Control | Range (engine's own `information/character_creation.md`) | Notes |
| --- | --- | --- |
| `emotion` | `angry`, `calm`, `disgust`, `fearful`, `happy`, `sad`, `surprise` | enum derived from `velvet_tts.controls.AVAILABLE`, not copied — an emotion the engine does not know can never be advertised here |
| `emotion_strength` | 0.0–2.0 | engine: ~0.5 normal, 1–2 extreme; may shift timbre |
| `gender` | `female`, `male` | the engine accepts no other spelling |
| `gender_strength` | 0.0–1.0 | 1.0 is strict; lower blends toward neutral |
| `speed` | 0.5–1.5 | higher is faster |
| `pitch` | −5.0–5.0 | semitones, independent of `speed` |

Only the controls you actually send reach the engine — an omitted one stays
unset rather than being pinned to a default the engine might read differently.

A described voice is built into a WAV and then cloned, so it reaches synthesis
exactly like a client-supplied reference; the temp file is deleted when the
request finishes.

## Text normalization (`normalize_text`)

Off by default, because it costs about 0.3–0.6 s per request. It is the
engine's neural normalizer (a llama.cpp GGUF), and it is what makes symbols,
math and formatted text speak correctly — measured here,
`For x in [-3, 5), |2x - 1/2| <= 10.5.` became
*"For x in the half-open interval from minus three to five, ..."*. Normalization
runs **outside** the synthesis lock and is excluded from the reported `rtf`: it
is a separate model with its own lock (`velvet_tts/text_normalizer/model_cpp.py`),
so the wall-clock in a response is backbone time only.

## Choosing what gets loaded: `VELVET_VOICE_LOAD_MODE`

| Value | Backbone | Normalizer | Voice generator | `normalize_text` / `voice_description` |
| --- | --- | --- | --- | --- |
| `all` (default) | ✓ | ✓ | ✓ | available |
| `tts` | ✓ | — | — | refused with a `422` |
| `normalizer` | ✓ | ✓ | — | `normalize_text` only |
| `voice_gen` | ✓ | — | ✓ | `voice_description` only |

A server that cannot serve a field says so twice: in that field's
`/capabilities` description ("Unavailable on this instance…") and in the `422`,
which names the variable to change. That is deliberate — the engine's own
`RuntimeError` ("VoiceLibrary was not loaded") would otherwise arrive as a `500`.

`load_mode` does **not** cover the voice generator's own retriever
(`ibm-granite/granite-embedding-small-english-r2`) or decoder
(`Aratako/MioCodec-25Hz-24kHz`): those are cached lazily *inside*
`generate_voice()`, so the **first `voice_description` request on a fresh box
pulls several hundred further megabytes inside the request** and took 3.2 s
here versus 0.12 s afterwards. The server logs a reminder of this at startup.
It deliberately does not pre-warm them: pre-warming would charge every
deployment for RAM only described voices need (~1.3 GB more VRAM once loaded).

## Performance and memory

Measured on one RTX 4070 (12 GB), bundle `small`, codec `48k`, one request at a
time, `load_mode=all`, everything already downloaded. `time` is the response's
own `time_used` (backbone only — see the normalization note above); `vram` is
`nvidia-smi`, which includes ~0.4 GB of desktop compositor on this box.

| Request | time | RTF | vram |
| --- | --- | --- | --- |
| first preset-voice request | 0.48 s | 0.209 | 1.2 GB |
| later preset-voice requests | 0.065–0.082 s | 0.028–0.036 | 1.2 GB |
| first `voice_description` request | 3.16 s | 1.584 | 2.3 GB |
| later `voice_description` requests | 0.124 s | 0.043 | 2.6 GB |
| `normalize_text` request | 0.098–0.125 s (0.4–0.7 s wall-clock) | 0.014–0.019 | 2.5 GB |
| clone from a 13 s reference | 0.110 s | 0.053 | 2.7 GB |
| host RSS once the generator has been used | — | — | 3.9 GB |
| an idle `load_mode=tts` instance | — | — | 0.97 GB total |

So: if nothing sends `voice_description`, run `load_mode=tts` or `normalizer`
and the whole engine sits at roughly half a gigabyte of VRAM. `seed` is
reproducible here — two requests with `seed: 7` returned byte-identical audio.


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
export VELVET_VOICE_HOST=127.0.0.1
python impl/server_velvetVoice.py
```

### Changing port

By default, `7500` is used. To choose a different port:

```
export VELVET_VOICE_PORT=8500
python impl/server_velvetVoice.py
```

### Choosing a GPU

Unlike LuxTTS, this engine really does address an ordinal — it builds
`torch.device(device)` and keeps `.index` — so:

```
export VELVET_VOICE_DEVICE=cuda:1
python impl/server_velvetVoice.py
```

`auto` is also accepted and means the engine's own choice (CUDA when there is
one, else CPU). `mps` and `xpu` are not: the engine rejects any device whose
type is not `cpu` or `cuda`. There is **no silent fallback** here — an
unavailable `cuda` is a startup error, not a quiet move to CPU.

### Small vs mini, and 48 kHz vs 24 kHz

```
export VELVET_VOICE_BUNDLE=mini    # 7M instead of 18M: lower quality, less RAM
export VELVET_VOICE_CODEC=24k      # skip the LavaSR enhancer: 24 kHz, a bit faster
python impl/server_velvetVoice.py
```

`VELVET_VOICE_FLOW_GAIN` (default `1.1`) is the conditioning gain baked into
the flow network at load time; the engine's README suggests `0.8`–`1.2` and
notes that higher can be more creative.

### Where the download goes

`VELVET_VOICE_CACHE_DIR` (default `velvet_models`) is resolved against the
server's working directory, so start the server from wherever you want the
~500 MB bundle to land.

### Bad configuration

Every numeric and enum variable above is checked when the module is imported —
before any weights are downloaded — and the last line of the startup traceback
names the offending variable, so a typo costs one line to find (the port knob
included: it is parsed at import, not inside `__main__`):

```
$ VELVET_VOICE_FLOW_GAIN=high python impl/server_velvetVoice.py
ValueError: VELVET_VOICE_FLOW_GAIN must be a number, got 'high'

$ VELVET_VOICE_BUNDLE=nano python impl/server_velvetVoice.py
ValueError: VELVET_VOICE_BUNDLE must be one of ('small', 'mini'), got 'nano'
```

The server never starts half-configured, and it never quietly falls back to a
default it did not ask for.

## Concurrency

Synthesis is serialized behind a server-side lock. `use_voice()` replaces the
engine's conditioned voice and **discards its CUDA-graph/KV runtimes**;
`generate()` then reads both. The engine serializes each of those calls with a
lock of its own, but that is not the same thing as making the *pair* atomic —
two overlapping requests would otherwise switch each other's voice
mid-generation.

Building a **described voice** happens inside the same lock. The engine's voice
generator has no lock anywhere in `velvet_tts/controls/` and drives
process-wide cached `SentenceTransformer` and MioCodec instances
(`controls/search.py`), so running it beside another request's generation would
both race those models and overlap two GPU jobs — the thing the lock exists to
prevent. `normalize_text` is the exception and runs outside it: that model owns
a lock of its own.

## Gotchas

- **`VELVET_VOICE_DEVICE=cuda:0` is not the same as `cuda`.** The engine does
  `if self.device == 'cuda:0': batch_size = 32` (`velvet_tts/pipeline.py`) — an
  exact string match, so naming the first GPU explicitly silently changes the
  engine's batch size and its memory profile. `cuda` (which resolves to GPU 0
  anyway) keeps the default batch size of 1.
- **A reference clip that is not speech can fail as a `500`.** The engine's own
  generation guard fires on a reference it cannot lock onto
  (`Generation reached its safety limit before EOS for batch rows [0]` — hit
  here with a 10 s sine tone). That is the engine refusing nonsense, not a
  client-correctable input shape, so it is not mapped to a `400`; send a real
  voice.
- **WAV subtypes other than PCM16 are fine.** The container is what is checked;
  `scipy.io.wavfile` reads float and 24-bit WAVs and the engine normalizes them
  (`velvet_tts/_audio.py`), so a 48 kHz float reference works.
- **Staging leftovers.** Reference clips and generated described voices land in
  `temp_audio_dir("velvet_voice_rest_api")` (under `$TMPDIR`) and are deleted
  per request. A killed worker can leave a file behind; wiping that directory
  reclaims the disk and nothing else depends on the names.
- **First described voice is slow, then fast.** See
  [Choosing what gets loaded](#choosing-what-gets-loaded-velvet_voice_load_mode):
  3.2 s then 0.12 s on this box, because the retriever and codec load lazily.