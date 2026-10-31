# Implementations

One FastAPI server per TTS engine. Each server:

- loads its model once on startup (HuggingFace download on first run,
  can be explicitly pointed at a locally-downloaded model via env vars
  to run 100% offline),
- exposes `GET /` (landing page), `GET /health`, `GET /capabilities`,
  `GET /docs`, and `POST /synthesize`,
- validates requests with a Pydantic model and derives `/capabilities` from
  that same model via [`tts-engine-common`](../tts-engine-common/README.md),
- rejects unknown fields (`422`) and bad reference audio (`400`) before
  touching the model.

More information:

- [Chatterbox](server_chatterbox.md)
- [OmniVoice](server_omnivoice.md)
- [Qwen3-TTS](server_qwen3TTS.md)
- [Qwen3-TTS (MLX)](server_qwen3TTS_mlx.md)
- [Faster Qwen3-TTS](server_fasterQwen3TTS.md)
- [dots.tts](server_dotsTTS.md)
- [Index-TTS](server_indexTTS.md)
- [LuxTTS](server_luxTTS.md)
- [VoxCPM](server_voxcpm.md)
- [Breeze TTS 2](server_breezeBlue.md)
- [Ming 3 TTS (0.5b)](server_ming3TTS.md)
- [Ming 3 TTS (MoE)](server_ming3TTS_moe.md)
- [Pocket TTS](server_pocketTTS.md)
- [Audio8 TTS (Realistic Air)](server_audio8TTS.md)
- [KittenTTS 2](server_kittenTTS.md)
- [VelvetVoice](server_velvetVoice.md)


## Running

The full parameter list for each server is at its `GET /capabilities` —
don't trust this README over that endpoint, the schema is the source of truth.

## Environment knobs

Every server reads its configuration from the environment **at import time**, so
a bad value is a startup error, never a setting that quietly didn't happen. The
numeric and boolean parsers are shared (`tts_engine_common.settings`), so all
sixteen servers accept the same spellings and fail the same way:

| Knob | Accepted | Example |
| --- | --- | --- |
| `<PREFIX>_PORT` (every server) | a whole number | `export VELVET_VOICE_PORT=8500` |
| `INDEXTTS_USE_BF16`, `INDEXTTS_USE_QWEN_EMO`, `BREEZEBLUE_FAST_ALL`, `MING3_TTS_TEXT_NORMALIZATION`, `POCKET_TTS_QUANTIZE` | `1`/`0`, `true`/`false`, `yes`/`no`, `on`/`off` — case and padding don't matter | `export POCKET_TTS_QUANTIZE=on` |
| `LUX_TTS_THREADS` | a whole number (and ≥ 1, which is LuxTTS's own rule) | `export LUX_TTS_THREADS=8` |
| `LUX_TTS_PROMPT_CACHE_SIZE` | a whole number (and ≥ 0; `0` disables the encoded-prompt cache, LuxTTS's own rule) | `export LUX_TTS_PROMPT_CACHE_SIZE=16` |
| `VELVET_VOICE_FLOW_GAIN` | a number (finite and positive, which is VelvetVoice's own rule) | `export VELVET_VOICE_FLOW_GAIN=0.9` |

```
$ LUX_TTS_THREADS=abc python impl/server_luxTTS.py
ValueError: LUX_TTS_THREADS must be a whole number, got 'abc'

$ BREEZEBLUE_FAST_ALL=ture python impl/server_breezeBlue.py
ValueError: BREEZEBLUE_FAST_ALL must be one of '1', 'true', 'yes', 'on', '0', 'false', 'no', 'off', got 'ture'

$ CHATTERBOX_PORT=85e1 python impl/server_chatterbox.py
ValueError: CHATTERBOX_PORT must be a whole number, got '85e1'
```

Two gotchas worth knowing before you write an env file:

- **An unrecognised flag is an error, not "off"** ([#100](https://github.com/scorbo2/tts-serve/issues/100)).
  Four servers used to read anything they didn't recognise as off, so
  `MING3_TTS_TEXT_NORMALIZATION=enabled` produced a healthy-looking server that
  didn't normalize text. An *empty* value (`FOO=`) is rejected for the same
  reason: an env file that lost its value should be reported, not guessed.
- **Range rules stay with the engine that owns them.** `THREADS >= 1` lives in
  `server_luxTTS.py` and `FLOW_GAIN > 0` in `server_velvetVoice.py`, beside the
  knobs they describe — the same split the device contract uses, where the
  grammar is shared and device availability is probed by each server.

## Language handling

Per [docs/02-language-handling.md](../docs/02-language-handling.md), the
`language` contract is a **two-letter lowercase code** (`en`, `fr`, `de`,
...); omitted or empty values are normalized to `en` at the request boundary
(shared helpers in `tts_engine_common.language`). Engines whose internal
format differs map it at their own server — the client never sees it:

- **Qwen3-TTS** maps codes to lowercase names (`en` → `english`);
- **Qwen3-TTS (MLX)** maps codes to lowercase names (`en` → `english`),
  identically to Qwen3-TTS;
- **faster-qwen3-tts** maps codes to lowercase names (`en` → `english`);
- **dots.tts** maps codes to uppercase (`en` → `EN`);
- **IndexTTS-2.5** maps codes to uppercase (`en` → `EN`) and accepts only
  the five advertised codes (`ar`, `en`, `es`, `ja`, `zh`) — anything else
  422s, because the engine would silently degrade to its `common` vocabulary.

Engines with auto-detection expose it as the special value `auto`
(Qwen3-TTS, Qwen3-TTS (MLX), faster-qwen3-tts, dots.tts).

**Ming 3 TTS** (both servers) needs no mapping table: the engine accepts the
two-letter codes as-is. Like IndexTTS-2.5, only the advertised codes pass
validation, and neither Ming task offers auto-detection, so there is no
`auto`.

**LuxTTS** and **Breeze TTS 2** are the no-support case: the engine has no
language parameter at all (LuxTTS's tokenizer auto-detects English and
Chinese per text segment; Breeze is bilingual and auto-detects from the
input text), so the server accepts any well-formed two-letter code for API
consistency, does not forward it, and advertises `languages: null` in
capabilities.

**Pocket TTS** is a single-language-per-instance engine: the model is chosen
at startup (`POCKET_TTS_MODEL`, or a custom config via `POCKET_TTS_CONFIG`
for community/offline checkpoints), so the server accepts any well-formed
two-letter code, does not forward it, and advertises `languages: null` in
capabilities (the no-support case) — the loaded checkpoint shows up in the
`model` label.

**Audio8 TTS** is the same no-support case with the opposite deployment
shape: one checkpoint speaks 23 languages and picks the language from the
input text, so there is nothing to forward and nothing to select at startup.
The server accepts any well-formed two-letter code, never forwards it, and
advertises `languages: null`.

**KittenTTS 2** is also the no-support case, with a twist: the language is
carried by the *speaker* — the engine has no language parameter, and its
115 built-in voices include non-English ones named after their language
(`German`, `Arabic`, ...). The server accepts any well-formed two-letter
code, does not forward it, and advertises `languages: null`.

**VelvetVoice** is the simplest no-support case: the engine has no language
parameter at all (its checkpoint is `english_18m_2026-10` and its reference
retriever is an English embedding model), so the server accepts any
well-formed two-letter code, does not forward it, and advertises
`languages: null`.

## Engine-specific notes

What you need in order to *choose* between engines: output rate, whether the
reference clip and its transcript are required, whether `language` is
forwarded, and the behaviour that surprises people. Nothing else lives here —
installation, env vars, limits, measured numbers and engine internals belong to
the linked document, and the authoritative parameter list is always that
server's own `GET /capabilities`.

- **[Chatterbox](server_chatterbox.md)** — 24 kHz.
  Conditions on the reference audio alone: there is no `reference_text` field,
  and only the clip's first 10 s is used. Output is PerTh-watermarked by the library.

- **[OmniVoice](server_omnivoice.md)** — 24 kHz.
  `reference_text` is optional; omit it and Whisper transcribes the clip (the
  first such request also pays the ASR model load). Clips over 20 s are trimmed
  at their largest silence gap rather than rejected.

- **[Qwen3-TTS](server_qwen3TTS.md)** — 24 kHz.
  `language` is an enum plus `auto` (codes map to the engine's names). Omitting
  `reference_text` transparently enables speaker-embedding-only mode, since the
  engine's in-context mode hard-requires a transcript.

- **[Qwen3-TTS (MLX)](server_qwen3TTS_mlx.md)** — 24 kHz, Apple Silicon via `mlx-audio`.
  ICL cloning only, so `reference_text` is **required** (no embedding fallback).
  MLX has no device knob (`device` is always `mlx`), and sampler knobs, long-text
  chunking, streaming and preset voices are not exposed.

- **[Faster Qwen3-TTS](server_fasterQwen3TTS.md)** — 24 kHz, CUDA-only.
  `xvec_only` (default `true`) is x-vector mode: `reference_text` is ignored and
  the voice stays consistent across requests, which is what sentence-by-sentence
  streaming wants. `xvec_only=false` is ICL mode: the transcript is **required**
  and the voice can vary, so hold `seed` fixed across a stream.

- **[dots.tts](server_dotsTTS.md)** — 48 kHz.
  The transcript is optional and `language` takes an enum plus `auto`. No device
  env var: the runtime picks CUDA or CPU itself, so the reported device is
  machine-dependent.

- **[Index-TTS](server_indexTTS.md)** — 22.05 kHz.
  Conditions on audio alone (no `reference_text`; the first 15 s are used). Five
  language codes, no `auto`. Has the richest emotion surface in the fleet — at
  most one of an emotion clip, an 8-slot named vector, or free text. `seed` is
  best-effort: the engine's inference API has no seed parameter.

- **[LuxTTS](server_luxTTS.md)** — 48 kHz.
  No `reference_text`: the engine transcribes the clip with Whisper, but the
  server caches the encoded result per clip (`LUX_TTS_PROMPT_CACHE_SIZE`,
  default 8), so repeated clips pay the ASR cost only once. Text the tokenizer
  empties is a `422`, and a clip with nothing transcribable inside its
  `prompt_duration` window (not its whole length) is a `400`. No language
  forwarding; `return_smooth` swaps the vocoder head. `tail_padding`
  (default 0.3 s) adds constant time to the engine's output-length estimate,
  which is sized from the reference's average speaking rate and leaves
  one- or two-word sentences too short — they end mid-word; `0` is the
  engine's own estimate. `calm_exclamations` (default off) sends `!` to the
  engine as `.` (`?!` as `?`): the model reads a sentence ending in `!` much
  higher and louder, close to shouting.

- **[VoxCPM](server_voxcpm.md)** — 48 kHz.
  Three modes: voice design, controllable cloning, ultimate cloning. Unlike most
  engines `reference_audio` is **optional** (voice design needs none), while
  `reference_text` without a clip is a `422`. The response's `seed` is the
  engine's `last_successful_seed`, which `retry_badcase` may have incremented.

- **[Breeze TTS 2](server_breezeBlue.md)** — 24 kHz, CUDA-only.
  Voice clone and voice direction only, so `audio_base64` **and** its exact
  `reference_text` are both required; `instruction` switches to direction, and a
  non-default `cfg_scale` requires it. `BREEZEBLUE_MODEL` must be a local
  checkpoint directory, not a Hub id.

- **[Ming 3 TTS (0.5b)](server_ming3TTS.md)** and **[Ming 3 TTS (MoE)](server_ming3TTS_moe.md)** — 44.1 kHz.
  Two servers because the two checkpoints pin conflicting dependencies; run them
  in separate environments. Language codes go to the engine verbatim, no `auto`.
  The 0.5b treats `reference_text` as optional and keeps content-hashed staged
  clips (its prompt cache is in memory, so only a restart makes a clip cold
  again). The MoE is ICL-only (`reference_text` **required**), picks its
  `seed`/`multilingual` task from the language code, and adds a `stopped` flag to
  the response.

- **[Pocket TTS](server_pocketTTS.md)** — 24 kHz, CPU-only.
  The voice comes from `audio_base64` (zero-shot; needs the gated weights), a
  preset `voice`, or the loaded language's default — asking for a clip *and* a
  preset is a `422`. One instance serves one language, so `language` is accepted
  but not forwarded. `POCKET_TTS_CONFIG` loads community YAML instead of a
  `POCKET_TTS_MODEL`, and presets are unavailable then.

- **[Audio8 TTS (Realistic Air)](server_audio8TTS.md)** — 44.1 kHz.
  The only engine with no package to install: the checkpoint ships its own
  modelling code (`trust_remote_code`). The clip and its exact transcript are one
  unit — each alone is a `422`. Nothing is ever truncated: the model's single
  2048-position text+audio budget is what makes the clip window 2–20 s and the
  text cap 1500 characters, and the response's `finished` flag is the truncation
  signal.

- **[KittenTTS 2](server_kittenTTS.md)** — 24 kHz.
  One of the checkpoint's built-in `voice`s **or** `audio_base64` cloning, never
  both. `reference_text` is optional (omitting it runs English-mode Whisper), and
  the advertised 5–30 s clip window is enforced at both ends before the clip is
  staged. Expression control lives inside `text` as tags.

- **[VelvetVoice](server_velvetVoice.md)** — 48 kHz (24 kHz with
  `VELVET_VOICE_CODEC=24k`).
  Three mutually exclusive voice sources — `audio_base64`, `voice_description`
  (a *described* voice, and the only thing the `emotion`/`gender`/`speed`/
  `pitch` controls apply to), or one of the bundle's 27 preset `voice`s; none
  of them is the `alba` default. Two sources together are a `422`. The only
  engine in the fleet that takes **WAV references alone**: it reads them with
  `scipy.io.wavfile`, so anything else is a `400`. The 3–40 s window is
  enforced at both ends (the ceiling is the engine's 512-slot KV budget, shared
  with the text); no language forwarding, and the preset list is not advertised
  because it lives in the downloaded bundle. `normalize_text` opts into the
  engine's neural text normalizer, and `VELVET_VOICE_LOAD_MODE` decides which
  of the two extras a process can serve — the others are a `422` naming it.


## Tests (`tests/`)

```bash
python -m pytest tests/
```

The suite runs **without torch, NumPy, soundfile, or any engine installed** —
`tests/stubs/` provides import-only stand-ins so the servers can be imported
and their HTTP surface exercised. Stubs are appended to `sys.path` *last*, so
on a machine with the real packages installed (e.g. a GPU box) the real ones
always win and the tests run against them.

What is covered:

- `GET /capabilities` — full-document snapshot per engine
  (`tests/snapshots/*.json`) plus targeted assertions (core fields, enums,
  sample rates).
- `GET /health` and the `GET /` landing page.
- `POST /synthesize` request-body validation: `422` on unknown fields,
  missing/empty fields, out-of-range values, and bad enum members.
- `POST /synthesize` reference-audio pre-flight: `400` on undecodable audio
  and clips shorter than the engine's minimum (the stub `soundfile.info()`
  parses real WAV headers via the stdlib `wave` module).
- `POST /synthesize` synthesis edge cases (Qwen3-TTS MLX, Breeze TTS 2):
  500 with a clear detail when the model generator yields no chunks
  (stubbed runtime, empty generator).
- The `/synthesize` success path with a fake model — pins what the server
  forwards to the engine: faster-qwen3-tts (the `xvec_only` mode flag and
  transcript handling), Breeze TTS 2 (request dict, template selection,
  guidance kwargs, seed/request-id forwarding), both Ming 3 TTS servers
  (engine task/knob forwarding, seed handling — server-side re-seeding on
  the 0.5b, engine-side on the MoE — and staged-file kept vs deleted per
  request), Pocket TTS (voice-source precedence and the voice-state LRU), and
  VelvetVoice (which of its three voice sources reaches the engine, which
  voice-generator controls get forwarded, which work runs inside the synthesis
  lock, and staged-file cleanup), LuxTTS (the encoded-reference prompt cache —
  what the cache key covers, what a hit skips — and the `tail_padding` speed
  solve, including the floor it is clamped to); real audio generation is still
  out of scope.
- Cross-server contract tests, one file per contract, run against every
  `impl/server_*.py` registered in that file's list (`SERVERS` /
  `SERVER_MODULES`) — a new engine that skips the registration is covered by
  none of them, so the registration step is part of adding an engine.
  `test_language_contract.py` (docs/02), `test_versioning_contract.py`
  (`RELEASE_VERSION` in `/health`, `schema_version` in `/capabilities`),
  `test_device_contract.py` (docs/01 D8: the device string is parsed by the
  shared grammar, the engine's own family set is declared as data, and the
  "does this GPU exist" check runs in the load path before the checkpoint —
  that file also globs `impl/server_*.py` and fails on an unregistered
  server), and `test_error_contract.py` (docs/01 §3.4.1: every server registers
  the shared redacting 422 handler, so a rejected request never gets its own
  multi-megabyte reference clip back), `test_enum_contract.py` (issue #97:
  no two servers may advertise the same enum member *set* in different orders,
  because pydantic's core-schema cache conflates them and `/capabilities` then
  depends on import order), and `test_exclusive_bound_contract.py` (issue #95:
  every bound the document marks `min_exclusive`/`max_exclusive` is posted back
  and must be rejected as a bound violation *at that field* — matched on `loc`
  and `type`, so a 422 caused by some other field cannot stand in for it). The device test's grammar cases import
  each server in a **fresh
  subprocess** with the device variable overridden, because the in-process
  suite pins that variable (`tests/_bootstrap.py`) and the grammar runs at
  import.

What is *not* covered: actual synthesis (needs a real model + GPU).  The
`/synthesize` success path is exercised only where a test installs a fake
model — the servers named in the bullet above.

### Snapshots

Regenerate after changing a server's request schema (or engine constants):

```bash
python tests/update_snapshots.py
```

Then review the diff. The dots.tts, IndexTTS-2.5 and KittenTTS snapshots
record the `device` observed on the generating machine; their tests compare
everything except `device` (machine-dependent — the runtime auto-selects)
and only assert the value is a sane one (`cuda`/`cpu` for dots.tts and
KittenTTS — the torch backend has no auto-MPS; `cuda`/`cpu`/`mps`/`xpu` for
IndexTTS-2.5).

### Gotchas

- The environment is pinned to the servers' documented defaults in
  `tests/_bootstrap.py` (shared with `update_snapshots.py`) so snapshots are
  deterministic regardless of ambient `*_DEVICE` / `*_MODEL` variables.
- Pydantic v2's lax validation coerces `"yes"`/`"true"`/`"1"` to booleans —
  the boolean-rejection tests use values that are *not* coercible.
- The stub `numpy` module must satisfy pytest's own introspection
  (`isscalar`, `bool_`, `ndarray`, `asarray`); see the comment in
  `stubs/numpy/__init__.py` if cross-suite runs start failing with
  `AttributeError: module 'numpy' has no attribute ...`.
