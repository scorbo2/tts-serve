# AGENTS.md

Instructions for an agent working in this repo — the things you cannot infer
from the code and would otherwise get wrong. **This file is not institutional
memory.** Rationale for a decision lives in `docs/`, the reason a test exists
lives in that test module's docstring, and per-engine behaviour lives beside the
engine in `impl/server_<name>.md`. Read [Where things live](#where-things-live)
before adding a paragraph here.

## Commands (run from repo root)

- Full test suite (no torch, GPU, or engine packages needed):
  `python -m pytest tts-engine-common/tests/ impl/tests/ tools/tests/`
- Single test: plain pytest, e.g. `python -m pytest impl/tests/test_server_omnivoice.py -k seed`
- After changing a server's request schema or engine constants: regenerate
  snapshots and review the diff, `python impl/tests/update_snapshots.py`
- `tts-engine-common` does **not** need installing for tests —
  `impl/tests/_bootstrap.py` (via `conftest.py`) puts it on `sys.path`.
- No lint, typecheck, formatter, lockfile, CI, or pre-commit is configured.
  Don't go looking for it and don't invent one.
- Running a server for real needs the engine package + a GPU, and downloads
  weights from HuggingFace on first start. The test suite never does this.
- `python3 tools/serve.py <engine>` launches an `envs/` environment (syncs the
  venv only when inputs changed, then execs the server); `tools/speak.py` is a
  stdlib-only client for any running server.

## Layout

- `tts-engine-common/` — shared FastAPI + Pydantic package. Hard constraint (D7):
  **no torch, no engine deps** — it must stay importable and testable on any
  box. NumPy/soundfile are imported *inside* function bodies and declared as the
  optional `audio` extra, so `import tts_engine_common` works without them.
- `impl/` — sixteen standalone servers, one per engine: `impl/server_<name>.py`
  + matching `impl/server_<name>.md` + `impl/tests/test_server_<name>.py`. Env
  config is documented in each module's docstring.
- `impl/tests/` — GPU-free HTTP-surface suite, committed `/capabilities`
  snapshots (`snapshots/`), import-only engine stubs (`stubs/`).
- `tools/`, `envs/`, `docs/` — client CLI, optional per-engine uv projects, design docs.

## Contract rules

The choices an agent reliably "fixes" back into a bug.

1. **The Pydantic `SynthesisRequest` is the source of truth.** `GET
   /capabilities` is *derived* from it at import time by `build_capabilities()`
   (D4). Change the model, then regenerate the snapshot — never hand-edit a
   capabilities doc or snapshot to match a model.
2. **`extra="forbid"` is deliberate** (D5): unknown fields must fail loudly with
   422. Don't soften it to `ignore`, and don't soften validation to avoid a big
   error body — the 422 redactor handles the size problem.
3. **Servers read env config at import time** (module-level `os.getenv`), so
   tests pin env in `impl/tests/_bootstrap.py` *before* any server import. That
   file is shared by `conftest.py` and `update_snapshots.py`; keep the pinned
   values in sync with the servers' documented defaults.
4. **Two version numbers, deliberately independent** (`tts_engine_common.core`).
   `RELEASE_VERSION` (str) is the release line: reported in every `/health` and
   in `FastAPI(version=...)`; bumped at the *start* of a release cycle in the
   same commit as the README changelog placeholder, matching the README heading
   and the git tag (tags have no `v` prefix). `SCHEMA_VERSION` (int) is the
   client-contract version, advertised only as `schema_version` in
   `/capabilities` and hard-gated by `speak.py`; bump it **only** on breaking
   contract changes (docs/01 §3.5), never for a new engine or additive param.
   The `tts-engine-common` package version is a third, unrelated number.
   Workflow: the `version-bump` skill. Test: `test_versioning_contract.py`.
5. **`/health` models subclass `CoreHealthResponse`**, overriding/adding only
   `serverType` (`Literal`) and the config-bound `model`/`device`. Never
   hand-roll a `HealthResponse` from `BaseModel` or re-declare `status`/`version`.

## Shared mechanism, local shape

The repo's recurring failure mode is sixteen servers each hand-rolling the same
helper and only one learning the edge case. These live once in
`tts_engine_common`; a server may adapt its engine's *shape*, never own a copy.
Each bullet is pinned by an identity check in the named test.

- **422 bodies** — register `add_validation_error_handler(app)` one line next to
  the app. Inputs are **redacted, not rewritten**: `*audio_base64` inputs are
  counted, other long strings previewed, body dicts walked; `loc`/`msg`/`type`/
  `ctx` untouched. Not a `SCHEMA_VERSION` bump. `test_error_contract.py`.
- **Output WAV** — `numpy_to_wav_bytes(audio, sample_rate)` (D9). No server may
  `sf.write(...)` its own output WAV; a `*_to_wav_bytes` helper may stay as the
  engine-shape hop to a 1-D float numpy array, but it must delegate. Wiring:
  `test_audio_contract.py`; arithmetic: `tts-engine-common/tests/test_audio.py`.
- **Request id** — `fid = new_request_id()` is the **first statement** of every
  `synthesize()`, and that same string prefixes every log line the request writes
  (`"[{}] "`, `fid` as first arg — including in request-scoped helpers, which
  take `fid` as a parameter), the response's `fid` extra, and the `[fid <fid>]`
  suffix on every 500 `detail`. Servers must not `import uuid` at all. 422s
  carry no id, nor does the global `Exception` handler; an engine with its own
  request ids gets *ours*. `test_request_id_contract.py`.
- **Language** — two-letter lowercase codes only; null/empty normalizes to `en`
  at the request boundary via the shared helpers; engines with another internal
  format map codes at their own server; auto-detection is the value `auto`.
  Enum fields must build their `Literal` with `canonical_language_literal()` and
  feed `build_capabilities`' `languages=` through `canonical_language_codes()` —
  **never** a hand-rolled `Literal[tuple(...)]`: CPython hashes `Literal` by the
  frozenset of its args, so pydantic's core-schema cache gives every model with
  the same code set the first-built schema, silently reordering another server's
  advertised enum (see the `canonical_language_codes()` docstring).
  `test_language_contract.py`, docs/02.
- **Device strings** — the *grammar* is shared, the *probing* is not (D8, docs/01
  §5.1). A server with a `<PREFIX>_DEVICE` knob declares its posture as data:
  `DEVICE_ENV`, `DEVICE_SETTING` (raw value; input to the parser only),
  `DEVICE_FAMILIES` (that engine's own grammar, never our opinion),
  `DEVICE_ALLOW_INDEX`, `DEVICE_SPEC = parse_device(...)` (import-time,
  torch-free), and `DEVICE = DEVICE_SPEC.requested` as the one string handed to
  the engine, `/health` and `/capabilities`. No knob ⇒ `DEVICE_ENV = None` (a
  bare `pass` fails the test). The CUDA *existence* check
  (`require_cuda_available(spec)`) runs at **model-load time, before the
  checkpoint load**, never at import (see docs/01 §5.1 for why). Capabilities
  echo the *parsed* configured string, never the raw env value; an unavailable
  device is a startup error, never a silent rewrite. `test_device_contract.py`.
- **Numeric/boolean env knobs** — `parse_int_setting` / `parse_float_setting` /
  `parse_bool_setting` (`tts_engine_common.settings`, D11) convert every number
  and flag: no `int(os.getenv(...))`, no `float(os.getenv(...))`, no re-pasted
  flag vocabulary, and `PORT` is module-level — never parsed in `__main__`,
  where nothing can test it. An unrecognised flag is a startup error, never
  "off"; range opinions (`THREADS >= 1`, `FLOW_GAIN > 0`) stay beside the knob.
  `test_env_config_contract.py`, docs/01 §5.4.
- **Payload valve** — `tts_engine_common.MAX_AUDIO_B64_CHARS` is the only copy of
  the number; a server aliases it as `MAX_AUDIO_B64_LEN` and never re-types the
  literal, and every `*audio_base64` field carries `max_length=`. The comment
  beside the alias must open with "Sanity valve for the request payload" and
  state a duration claim **naming its own sample rate** (`~156 s of 24 kHz`) that
  actually divides (`pcm_seconds_for_b64_chars()`).
  `test_payload_cap_contract.py` checks the wording *and* the arithmetic.

## Cross-server conventions

- **Locks**: any engine that mutates shared state during generation (KV/prompt
  caches, flags flipped on a vocoder, `torch.compile`d functions,
  `@torch.inference_mode()`, non-thread-safe samplers) is serialized behind a
  per-server `_synthesis_lock`; seeding, staging, and any guard that reads
  mutable engine state happen **inside** it. An engine whose *voice* is state
  rather than an argument (VelvetVoice: `use_voice()` then `generate()`) needs
  both calls inside one lock even when the engine claims to be thread-safe —
  its own lock covers each call, not the pair. Same rule for any subsystem with
  **no** lock of its own (VelvetVoice's voice generator drives process-cached
  retrieval/codec models); a subsystem that owns a lock (its text normalizer)
  stays outside.
- **Reference clips**: if the engine caches an encoded prompt per path, stage the
  clip as a content-hashed (SHA-256) temp file and **keep** it (deletion races a
  queued request for the same clip; wiping the staging dir reclaims disk only). A
  one-shot engine gets a UUID-named temp file deleted per request, even on
  failure. Engines that demand a file path get one written; engines that accept
  `(samples, rate)` stay in-memory.
- **`languages: null`** in capabilities is the docs/02 *no-support* case: the
  server accepts any well-formed two-letter code but does not forward it. Don't
  "fix" it into a fake enum.
- **`seed` honesty**: echo what the engine actually honoured — where it retries
  with an incremented seed, the response carries the engine's
  `last_successful_seed`, not the requested one. Document near-exact CUDA
  reproducibility as such; never promise bit-exact GPU output.
- **Shared enum member sets**: two engines advertising the same *set* of enum
  members (Pocket TTS and VelvetVoice both list the engine's 27 voice names)
  collide in pydantic's core-schema cache — CPython hashes `Literal` by the
  frozenset of its args, so the first-built schema supplies both enum orders and
  `/capabilities` depends on import order. Never copy a checkpoint-owned list
  into a second server: read it from the loaded model and validate per request
  (what VelvetVoice's `voice` does); if both truly need an enum, sort it in
  both, as `canonical_language_codes()` does for languages. Pinned by
  `test_enum_contract.py` — two module imports never reproduce the collision,
  so only a fleet-sized test can catch it.

## Test gotchas

- `impl/tests/stubs/` are **import-only** stand-ins, appended to `sys.path`
  *last* so real packages win on a GPU box. The `soundfile` stub does `info()`
  (real WAV headers) but `read()`/`write()` raise — self-skip any test needing a
  real encode. `transformers` is stubbed because Audio8 has **no engine package**
  (its model code ships inside the checkpoint, loaded via `AutoModel`).
- Pydantic v2 lax mode coerces `"yes"`/`"true"`/`"1"` to booleans — boolean
  rejection tests must use values that are *not* coercible.
- **Config-rejection assertions use `helpers.finalStderrLine(result)`.** A
  traceback echoes the offending source line, which already names the variable —
  so `env_var in result.stderr` passes for a module that never named it (#100).
- Some snapshots record the `device` observed on the generating machine (dots.tts,
  IndexTTS and KittenTTS auto-select); those tests compare everything **except**
  `device`. That is intentional — don't "fix" the mismatch.
- Stub↔engine mirroring is documented at each stub's declaration site
  (`stubs/ming_tiny/task_protocol.py` vs the vendor's `FORMAL_*`,
  `stubs/pocket_tts/default_parameters.py` vs the custom-config fallback). If the
  vendor changes, regenerate the stub *and* the snapshot.
- If a cross-suite run dies with `AttributeError: module 'numpy' has no
  attribute ...`, read the comment in `stubs/numpy/__init__.py`.
- The suite covers the HTTP surface plus wherever a fake model stands in for the
  200 path; actual synthesis is not tested. Inventory: `impl/README.md` §Tests.

## Where things live

Put a fact in **one** place, preferring the place nearest the code it describes:

| Kind of fact | Home |
| --- | --- |
| Installing/running/configuring one engine; its modes, limits, gotchas | `impl/server_<name>.md` |
| Cross-engine comparison (rate, required fields, `language` support) | `impl/README.md` |
| A binding design decision (D1–D10) and its alternatives | `docs/01-server-generification.md` |
| The `language` contract | `docs/02-language-handling.md` |
| The client CLI | `docs/03-speak-script.md` |
| `envs/` and `tools/serve.py` | `docs/04-engine-environments.md` |
| Why a cross-server test exists, bug history included | that test module's docstring |
| Measured numbers (VRAM, RTF, timings) | the per-engine doc, or a GPU-box ticket |
| Release-to-release changes | `README.md` changelog |
| Steps for a recurring task | `.agents/skills/` (`new-tts-engine`, `version-bump`) |

**Before adding here**: if a paragraph says *what happened*, it belongs in a
ticket or a docstring; if it says *what the code does*, it belongs beside the
code. Only "what a future agent must do differently" qualifies. This file is
loaded into every agent's context, so it has a budget: keep it under ~15 KB, and
treat any single bullet passing ~12 lines as a sign that it has become
documentation rather than instruction — move the detail to `docs/` and leave the
rule plus a pointer. Prefer a pointer over a paragraph.

## Adding a new engine

Copy the pattern: `impl/server_<name>.py` (config + deps in the module
docstring, `extra="forbid"` request model, capabilities derived at import) +
`impl/server_<name>.md` + `impl/tests/test_server_<name>.py` + an import-only
stub in `impl/tests/stubs/` + a snapshot from `update_snapshots.py`. The
`new-tts-engine` skill walks the whole workflow.

Then **register it** — an engine that skips this passes its own suite while
covered by none of the contract tests:

- `SERVERS` in `impl/tests/test_language_contract.py`; `SERVER_MODULES` in
  `test_versioning_contract.py`, `test_device_contract.py`,
  `test_error_contract.py`, `test_audio_contract.py`,
  `test_request_id_contract.py`, `test_enum_contract.py`,
  `test_exclusive_bound_contract.py`
- All eight carry `test_registeredServersCoverEveryImplServerScript`, backed by
  `assertRegistryCoversEveryServerScript()` in `impl/tests/helpers.py` — a
  missed registration fails loudly in the file that has it.
- `test_constant_contract.py`, `test_payload_cap_contract.py` and
  `test_env_config_contract.py` need nothing: they scan every script with
  `serverScriptStems()`.
- Pin its env in `impl/tests/_bootstrap.py`, add it to the `impl/README.md`
  engine notes, and document its `language` code→engine mapping in its own
  `impl/server_<name>.md` (docs/02's table is a historical migration table).

There is no parameter table in this repo to keep in sync — `GET
/capabilities` *is* the parameter documentation (rule 1). See
`docs/00-project-overview.md` Goal 3 for the intended workflow.
