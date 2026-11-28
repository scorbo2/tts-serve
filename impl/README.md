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


## Running

The full parameter list for each server is at its `GET /capabilities` —
don't trust this README over that endpoint, the schema is the source of truth.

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

## Engine-specific notes

- **Pocket TTS** — CPU-only, 24 kHz. Reference audio is **optional**: the
  voice is `audio_base64` (zero-shot clone; needs the gated weights, else a
  `400`), else a preset `voice`, else the loaded language's default preset;
  clip + preset together is a `422`. No `reference_text` field (the engine
  has no use for a transcript). One instance serves one language
  (`POCKET_TTS_MODEL`, or `POCKET_TTS_CONFIG` for community/offline YAML
  checkpoints — mutually exclusive; presets `422` with a custom config);
  `language` is accepted but not forwarded. `seed` is
  meaningful and reproducible on CPU. Conditioned voice states are cached
  per clip hash / preset (LRU of 8). Synthesis is serialized with a lock:
  `generate_audio()` is not thread-safe and the sampler uses the global
  torch RNG.

- **Chatterbox** — no `reference_text` field: it conditions purely on the
  reference audio. Output is PerTh-watermarked by the library itself. Only the
  first 10 s of the reference clip are used.
- **OmniVoice** — omitting `reference_text` triggers an on-the-fly Whisper
  transcription; the first such request pays the ASR model load. References
  over 20 s are trimmed at the largest silence gap.
- **Qwen3-TTS** — `language` takes two-letter codes (`en`, `zh`, ...) or
  `auto` for auto-detection (mapped to the engine's lowercase names
  internally). Omitting `reference_text` transparently enables
  speaker-embedding-only mode (`x_vector_only_mode`), since the engine's
  in-context mode hard-requires a transcript.
- **Qwen3-TTS (MLX)** — Apple-Silicon-native counterpart to Qwen3-TTS, run
  through `mlx-audio` instead of `qwen_tts`/PyTorch, for a controlled A/B
  comparison between the two backends. ICL cloning only, so `reference_text`
  is **required** (no speaker-embedding fallback). No device env var: MLX has
  no device-selection knob, so `device` is always reported as `mlx`. `seed`
  is meaningful (seeds MLX's global RNG via `mx.random.seed()`, which drives
  the talker's token sampling). Does not (yet) expose `temperature` /
  `top_p` / `repetition_penalty`, long-text chunking, streaming, or
  voice-library profiles — see
  [server_qwen3TTS_mlx.md](server_qwen3TTS_mlx.md) for the full list.
- **faster-qwen3-tts** — CUDA-only fork of Qwen3-TTS (its CUDA-graph backend
  rejects non-CUDA devices at load time; PyTorch ≥ 2.5.1 required).
  `xvec_only` (default `true`) selects x-vector mode: the reference audio
  supplies a speaker embedding, the voice stays consistent across requests
  (recommended for sentence-by-sentence streaming), and `reference_text` is
  ignored. `xvec_only=false` switches to ICL mode: `reference_text` becomes
  **required** (no automatic fallback to x-vector mode) and the voice can vary
  between requests — pass the same `seed` for each sentence when streaming.
  `language` takes two-letter codes or `auto` (mapped to the engine's
  lowercase names).
- **dots.tts** — 48 kHz output (unlike the 24 kHz engines). The runtime
  demands a file path for the prompt audio, so the server writes a temp file;
  the reference transcript is optional. `language` takes two-letter codes or
  `auto` (mapped to the engine's uppercase codes / `auto_detect`).
- **IndexTTS-2.5** — 22.05 kHz output (third distinct rate). No
  `reference_text` field: it conditions on the reference audio alone, and
  only its first 15 s are used (hard cut). The engine wants file paths for
  prompt audio, so reference clips are staged as content-hashed (SHA-256)
  temp files that are *kept* — the model caches conditioning per path, so
  per-request deletion would race a queued request for the same clip; wipe
  the staging dir to reclaim space. Emotion is steered with at most one of
  `emotion_audio_base64` (a second clip; `emotion_alpha` blends it with the
  speaker's own emotion),   `emotion_vector` (8 components
   `[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]` —
   the same names the capabilities doc advertises in `item_labels`), or
   `emotion_text` (free text; requires starting the server with
   `INDEXTTS_USE_QWEN_EMO=1`, else 400). `duration_factor` stretches
   (>1) / compresses (<1) output length. `seed` is best-effort (the engine's
   inference API has no seed parameter).
- **LuxTTS** — 48 kHz output (with dots.tts). No `reference_text` field:
  the engine *always* transcribes the reference clip with Whisper
  (openai/whisper-base on GPU, whisper-tiny on CPU) and conditions on that —
  every request pays the ASR cost, and the first request after startup also
  pays a one-time librosa initialisation (~10 s). No `language` forwarding:
  the engine's tokenizer auto-detects English and Chinese per segment
  (other scripts are dropped). The engine's two "nothing to speak" crashes
  are pre-flighted: text the tokenizer empties (`...`, `1234`, Markdown
  fences, emoji, Cyrillic/Japanese/Korean text) is a **422**, and a reference
  clip whose transcribable window — the first `prompt_duration` seconds, not
  the whole clip — yields no Whisper transcript is a **400**; both checks run
  under the synthesis lock. See
  [server_luxTTS.md](server_luxTTS.md#nothing-to-speak) for the measured
  tokenizer table and the reference-clip gotchas. `seed` is meaningful (solver
  initial noise from the PyTorch RNG): bit-identical output on CPU,
  near-identical on CUDA (non-deterministic GPU kernels). The runtime demands
  a file path for prompt audio,
  so the server writes a temp file; the reference is one-shot (no engine
  prompt cache), so the file is deleted per request. Synthesis is serialized
  with a lock: `generate_speech()` mutates the shared vocoder's `return_48k`
  flag in place. `return_smooth` selects the 24 kHz vocoder head
  (upsampled to 48 kHz) instead of the full-band 48 kHz head — same rate,
  different artifact profile; try it if you hear metallic artifacts.
- **VoxCPM** — 48 kHz output (with dots.tts and LuxTTS). Supports three
  modes: voice design (no reference audio -- a `(control instruction)` prefix
  in `text` steers the generated voice), controllable cloning (reference audio
  only), and ultimate cloning (reference audio + exact transcript). Unlike most
  tts-serve engines, `reference_audio` is **optional** in capabilities (voice
  design needs no clip); `reference_text` is only accepted together with
  `audio_base64` (a transcript alone is a `422`). Cloning needs a VoxCPM2
  checkpoint -- the engine rejects reference audio on VoxCPM1 models. No
  `language` forwarding: the text encoder auto-detects the language from input
  text (30 supported). `seed` is meaningful -- bit-identical on CPU, near-
  identical on CUDA (non-deterministic GPU kernels); the response echoes the
  seed the engine actually used (it increments the seed on bad-case retries).
  The runtime demands a file
  path for reference audio, so the server writes a temp file; the engine
  re-encodes each request (no path-keyed cache), so the file is deleted per
  request. Synthesis is serialized with a lock: KV caches are mutated in place,
  `torch.compile`d functions are not re-entrant, and `@torch.inference_mode()`
  contexts are thread-affine.
- **Breeze TTS 2** — CUDA-only (the streaming runtime hard-rejects non-CUDA
  devices). Voice clone and voice direction only — the engine's voice-design
  mode is deliberately not exposed (the client does not support it), so
  `audio_base64` and `reference_text` (the exact transcript) are both
  **required**. An optional `instruction` switches to voice direction
  (same speaker, steered delivery); `cfg_scale` (default 1.0, README
  recommends 4) strengthens instruction-following (a non-default value
  requires `instruction` — 422 without it, since the CFG branch only
  exists in voice-direction mode). No `language` forwarding:
  the engine auto-detects English/Chinese from text, so capabilities
  advertise `languages: null`. `seed` is meaningful (near-exact on CUDA —
  non-deterministic kernels). The checkpoint must be a *local directory*
  (the bundled `audio_tokenizer/` subdirectory is read from disk); the
  runtime demands a file path for reference audio and re-encodes it per
  request, so the temp file is deleted per request. Synthesis is serialized
  with a lock (shared KV/codec state; the engine's own API is single-request).
  `BREEZEBLUE_FAST_ALL=1` enables the CUDA-graph fast path (one-time warmup
  from the engine repo's `configs/fast.json`, ~14.4 GiB vs ~7.7 GiB eager).
- **Ming 3 TTS** — 44.1 kHz output (new rate; the engine family's audio VAE
  rate). The checkpoint comes in two flavors with **conflicting dependency
  pins**, so there are two servers in two environments: `server_ming3TTS.py`
  (0.5b dense, `ming_tts`) and `server_ming3TTS_moe.py` (7.9B MoE that the
  engine confusingly calls "tiny", `ming_tiny`). The engine is a bare git
  repo — both servers need the repo root on `PYTHONPATH` (guarded import
  with an actionable startup message). `language` codes (`zh,en,ja,ko,de,fr,es`)
  are passed verbatim — no server-side mapping — and there is no `auto`.
  The 0.5b server treats `reference_text` as an optional refinement
  (omitted = speaker-embedding-only fallback, Qwen3-TTS convention) and
  keeps content-hashed staged clips on disk (the engine caches encoded
  prompts per path **in memory**; same-seed requests reproduce each other
  once the clip's prompt is warm, the cold first request only after a
  server restart — server-side `seed_everything` inside the lock). The MoE server is
  ICL-only: `reference_text` is **required** (422, Qwen3-TTS MLX
  convention), the `seed`/`multilingual` engine task is selected from the
  language code, the seed goes to `generate()` (the engine seeds itself),
  temp clip files are deleted per request, and the response carries an
  extra `stopped` flag (false = possibly truncated). Sampler defaults come
  from the engine's `ming_tiny.task_protocol` `FORMAL_*` constants — the
  test stub mirrors them; keep them in sync.
- **Audio8 TTS (Realistic Air)** — 44.1 kHz output. The only engine here with
  **no package to install**: the checkpoint carries its own transformers
  modelling/processor code (`trust_remote_code=True`), so the server imports
  `AutoModel`/`AutoProcessor` and nothing engine-specific — the test stand-in
  is the `transformers` stub, and there is no `audio8_*` stub to write. Do
  not import the repo's `audio8_tts_infer.py` CLI: its prompt cache is keyed
  by text alone and would leak one clip's voice into the next request. The
  clip and its **exact** transcript are one unit (`reference_text` is
  mandatory with `audio_base64`, invalid without it — both halves 422); no
  ASR of any kind, and no reference at all means the checkpoint's own voice.
  The model's single 2048-position text+audio context is why the clip window
  is 2–20 s and the text cap 1500 characters, why nothing is ever truncated,
  and why an over-budget prompt is a measured 400 rather than an engine
  ValueError. The window is enforced on the **decoded** samples (a container
  header is only an advertisement — a clip whose header and audio disagree by
  over 0.5 s is a 400), which is why an MP3 with no `Xing`/`Info`/`VBRI`
  length table is refused too: without one, libsndfile guesses the duration
  from the first frame and stops there (measured: a 40 s VBR MP3 read back as
  6.7 s). `max_new_tokens` counts audio *frames* (~21.5/s of audio); the server
  clamps it and `retry_max_new_tokens` to the context the prompt leaves over —
  exactly as the engine does — and it rejects (400) a prompt that leaves under
  256 frames (~12 s) over, because the engine would otherwise answer with a
  single 46 ms frame and call it `finished` (measured). `retry_max_new_tokens` mirrors the CLI's one
  retry; the response carries an extra `finished` flag (false = ran out of
  budget). No temp files: the processor takes in-memory samples. Synthesis is
  serialized (the model's `_setup_generation_caches` rewrites caches on its
  own instance).
- **KittenTTS 2** — 24 kHz. 1.7B-parameter 1-bit speech LM with two speaker
  sources: `voice` (one of the checkpoint's 115 built-in voices — unknown
  names get a runtime `422`, the table is checkpoint data so it is not a
  capabilities enum) or `audio_base64` zero-shot cloning; the two together
  are a `422` (the engine treats them as mutually exclusive). With neither,
  the checkpoint's default voice (`Bruno`) speaks, so `reference_audio` is
  optional in capabilities. `reference_text` is optional — omitting it
  triggers an on-the-fly Whisper transcription that runs in English mode
  (send the transcript for non-English clips); a transcript without a clip
  is a `422`. The advertised 5–30 s clip window is enforced at **both** ends
  (`400` outside it, checked before staging; nothing is truncated). Clips are
  staged content-hashed and **kept** (the engine caches the encoded clip and
  embedding per path). Expression control
  lives inside `text` (`[emotion]` / `<event>` / `(((emphasis)))`, engine:
  early beta) plus `preset` (`stable`/`expressive`) and raw sampler knobs.
  No `language` forwarding (the voice carries the language). `seed` is
  meaningful (bit-exact on CPU, near-exact on CUDA). Synthesis is serialized
  with a lock (shared pending-speaker-embedding state). The server refuses
  legacy ONNX checkpoints at startup (different engine API).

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
  guidance kwargs, seed/request-id forwarding), and both Ming 3 TTS servers
  (engine task/knob forwarding, seed handling — server-side re-seeding on
  the 0.5b, engine-side on the MoE — and staged-file kept vs deleted per
  request); real audio generation is still out of scope.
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
  multi-megabyte reference clip back). The device test's grammar cases import
  each server in a **fresh
  subprocess** with the device variable overridden, because the in-process
  suite pins that variable (`tests/_bootstrap.py`) and the grammar runs at
  import.

What is *not* covered: actual synthesis (needs a real model + GPU).  The
`/synthesize` success path is exercised only where a test installs a fake
model (faster-qwen3-tts, Breeze TTS 2, Ming 3 TTS ×2).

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
