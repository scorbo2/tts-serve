---
name: new-tts-engine
description: Use when adding a new TTS engine to tts-serve — writing a new impl/server_<name>.py, its import-only stub in impl/tests/stubs/, its test file, the snapshot/_bootstrap/README registration, and (when useful) an envs/<engine>/ uv environment for tools/serve.py. Covers the engine-research checklist and the exact file structure to follow.
---

# Adding a new TTS engine

Workflow for wrapping a new open-source TTS engine as a tts-serve FastAPI server
(design: `docs/01-server-generification.md` decisions D1–D7; `docs/00-project-overview.md` Goal 3).

Canonical references — copy their structure exactly, adapt only where the new engine
forces you to: `impl/server_chatterbox.py` (standard case; engine speaks codes natively),
`impl/server_qwen3TTS.py` (code → name mapping table), `impl/server_dotsTTS.py`
(auto-device, code + `auto` mapping, 48 kHz variant), `impl/server_luxTTS.py` (no language
forwarding, `languages=None`, one-shot temp file), `impl/tests/test_server_chatterbox.py`,
`impl/tests/stubs/chatterbox/`. For the optional uv environment (Phase 6):
`envs/chatterbox/pyproject.toml` (engine pins a PyPI torch, no index settings of its own) and
`envs/omnivoice/pyproject.toml` (engine declares its own CUDA indexes). General repo
conventions live in `AGENTS.md` — read it first.

## Phase 1 — Research the new engine

Clone the engine; read its README and the source around its `generate()`/`synthesize()`
entry point (and any demo app). Extract:

| Question | Why it matters |
|---|---|
| PyPI package name **and** import name | `dots.tts` imports as `dots_tts` — the stub directory must match the *import* name |
| Model class + constructor signature | Device arg? HF id/path arg? What constants it exposes at module level |
| Default HuggingFace checkpoint | Becomes the `<NAME>_MODEL` env default and the `model` field in capabilities |
| `generate()` inputs | text; prompt/reference audio (bytes, file path, or array?); reference transcript (required / optional / absent?); language (**what the engine itself wants internally**: codes? names? uppercase codes? an auto-detection sentinel? or nothing?); seed (argument, or set RNG manually?) |
| Output format | tensor shape (`(1, N)` vs `(N,)`), float range, and **sample rate** — read the engine's own constants, never assume 24 kHz |
| Watermarking? | drives the `watermarked` flag (Chatterbox applies PerTh inside the library) |
| Language table | The API contract is fixed — two-letter lowercase codes, null/empty → `en` (docs/02). This decides only *how the server adapts*: engine keyed by codes (Chatterbox) → `Literal` over its codes; engine speaks a different format (Qwen3 lowercase names, dots.tts uppercase) → private code → engine-value mapping table, `Literal` over the *codes*; no table / free-form (OmniVoice, ~646 langs) → `str \| None` + `validate_language_code` after-validator (pass `allow_auto=True` if the engine offers auto-detection), `languages=None` in capabilities. See "Language contract" below |
| Numeric knob bounds | For **every** float/int knob, read what the engine *does* with a degenerate value instead of assuming a sane range, then bound it in the request model. A sampling `temperature` of 0 is the classic: an engine that divides the logits by it yields NaN probabilities (Chatterbox `T3.inference`, faster-Qwen3 `sampling.py`), and one that forwards it to Hugging Face gets `TemperatureLogitsWarper`'s outright `ValueError` (IndexTTS, Qwen3-TTS, KittenTTS) — either way a 500 the server should have made a 422 (`gt=0.0`, issue #95). **But the same name can mean the opposite**: a *flow-matching* `temperature` scales the SDE noise (`sigma * sqrt(temperature)`), where 0 is the deterministic **default** (both Ming 3 TTS servers) — bounding those `gt=0.0` would reject every default request. Read the sampler, not the parameter name |
| Audio constraints | minimum usable duration (→ `MIN_PROMPT_DURATION_S`), truncation behavior (e.g. Chatterbox's first-10 s), does it demand a **file path** for prompt audio? |
| Thread safety | shared mutable model state between calls? → needs a `_synthesis_lock` (see the comment in `server_chatterbox.py`) |
| Device support | Does the engine take a device arg at all, and **what string does its own code do with**? Read the loader, don't guess: a value that reaches `torch.device(...)`/`device_map=` accepts `cuda:<index>`; a value compared to a literal (`if self.device != "cuda"`) or rebuilt with a hard-coded ordinal (`torch.device(device, 0)`) does **not** — there an index silently lands on the wrong device, so refuse it and document `CUDA_VISIBLE_DEVICES`. No device arg / auto-select only → `DEVICE_ENV = None` (dots.tts, Pocket TTS, Qwen3-TTS MLX), and the snapshot test must skip `device`. See "Device contract" below (docs/01 D8) |
| Install route | PyPI or git-only? Does the latest **PyPI release** have every symbol the server imports? (Chatterbox's 0.1.7 lacks `MULTILINGUAL_T3_MODELS`, so only a git install works.) Extras or git-only dependencies (IndexTTS `--all-extras`, LuxTTS `linacodec`)? Drives the docstring's install line, `impl/server_<name>.md`, and whether Phase 6 is needed |
| Torch setup | The engine pyproject's torch/torchaudio pins, `[tool.uv.sources]` index names/URLs, any `constraint-dependencies`. Is there a CUDA build for aarch64 Linux? (None before torch 2.9 / cu130.) Does the engine call `torchaudio.load`/`save`? (Moved to TorchCodec in 2.9.) Feeds Phase 6 |
| Python version | Minor version of the engine's own venv → the env's `.python-version`, so uv reuses the cached torch wheels |

## Phase 2 — Server script: `impl/server_<name>.py`

Follow the section layout of `server_chatterbox.py` exactly:

1. **Module docstring** — what it does, every env var with its default, the
   `pip install <engine-pkg> fastapi uvicorn loguru soundfile` + tts-engine-common line
   (`pip install git+https://…` when PyPI is missing or lags — see Phase 1 "Install route"),
   plus "Or use the uv environment in envs/<engine>/ (python3 tools/serve.py <engine>)"
   if Phase 6 adds one (pattern: `server_chatterbox.py` docstring), usage.
2. **Config** — `os.getenv` at **import time** (module level). Fail-fast `_validate_config()`
   for enumerated values (model name, cache dirs). The **device** value is *not* parsed
   by hand: it goes through the shared `parse_device()` — see "Device contract" below.
   Neither is a **number or a flag**: `parse_int_setting` / `parse_float_setting` /
   `parse_bool_setting` (D11) read `<PREFIX>_PORT`, thread counts, gains and on/off knobs
   and name the variable in the message; `int(os.getenv(...))` and a re-pasted
   `in ("1", "true", "yes", "on")` both fail `test_env_config_contract.py`.
3. **Constants** — `SEED_MIN`/`SEED_MAX` (all current servers use 1–1000),
   `MIN_PROMPT_DURATION_S`, and `MAX_AUDIO_B64_LEN = MAX_AUDIO_B64_CHARS` — the last is
   imported from `tts_engine_common` and aliased, never re-typed as a literal (Phase 5 item 9).
4. **`SynthesisRequest`** — `model_config = ConfigDict(extra="forbid")` (non-negotiable, D5).
   Core fields first (`text` with a whitespace-rejecting validator, `audio_base64`,
   `reference_text` *if* the engine uses a transcript, `language` — build it per the
   "Language contract" section below, `seed`), then
   engine-specific knobs whose defaults mirror the engine's own defaults.
   A core field the engine can't use is **omitted entirely** (Chatterbox has no
   `reference_text`) — never stubbed with a dead `None`.
5. **`SynthesisResponse(CoreSynthesisResponse)`** — add `fid: str` plus any engine extras you
   actually report back. `fid` is not decoration: it is the id the handler minted on its first
   line (step 12) — minting a second one in the response is the bug in docs/01 D10 / issue #82.
6. **`HealthResponse(CoreHealthResponse)`** — subclass the shared /health core
   (`status`, `model`, `device`, and the `version` field carrying the shared
   `RELEASE_VERSION` constant — all imported from `tts_engine_common`) and
   override/add only `serverType` (a `Literal`) plus `model`/`device` bound to
   the import-time config constants. Never hand-roll the health model from
   `BaseModel` or re-declare `version`/`status` — `test_versioning_contract.py`
   asserts every server subclasses the core.
7. **`CAPABILITIES = build_capabilities(...)`** — stable engine slug (e.g. `"dots.tts"`),
   model label, device, the **real** sample rate, `watermarked`, `reference_audio` spec
   (required/formats/min_duration_s/note), `languages` (list or `None`), `overrides`
   (UI sugar — `step`, `advanced` — only; overrides that contradict validation are rejected at import).
8. **`app` + `lifespan`** — load the model at startup; on shutdown `del` the model and
   `torch.cuda.empty_cache()`.
9. **`/capabilities` route + the shared 422 handler** — `app.add_api_route("/capabilities", capabilities_endpoint(CAPABILITIES), ...)`, then
   `add_validation_error_handler(app)` right after it (docs/01 §3.4.1: without it a 422 re-transmits
   the client's multi-MB `audio_base64`; `test_error_contract.py` asserts the app's
   `RequestValidationError` slot holds that shared handler — a hand-rolled or missing handler fails).
10. **Runtime** — dataclass + lazy `_get_runtime()`; `_synthesis_lock = threading.Lock()`
    where the model has shared mutable state. If the server guards device availability,
    its `_check_device_available()` runs inside `_get_runtime()` **before** the loader —
    after the `if _runtime is None:` gate, before a single byte of checkpoint is read.
11. **Global exception handler** → 500 with a message (copy verbatim).
12. **Endpoints** — `/` (HTML landing page), `/health`, `/synthesize`:
    `fid = new_request_id()` as the **first statement** of `synthesize()` (docs/01 D10: every
    `logger` call the request makes opens with `"[{}] "` and passes `fid` first, the response
    carries that same `fid`, and every 500 this handler raises ends its `detail` with
    `f"[fid {fid}]"`; a request-scoped helper outside the handler takes `fid` as a parameter
    rather than logging anonymously — LuxTTS's two guards are the model. Do **not** `import
    uuid` in a server: `test_request_id_contract.py` fails the module that does) →
    `decode_base64` → `_check_reference_audio` (header-only `sf.info`, 400s) → seed resolution →
    timed `generate()` under the lock → `compute_rtf` →
    `numpy_to_wav_bytes(audio_array, sample_rate)` from `tts_engine_common` (D9: it sanitises
    NaN/inf *before* clamping, which a hand-rolled `np.clip` does not) → 500 with message on
    failure. Convert the engine's output (torch/MLX tensor, int16 buffer) to a 1-D float numpy
    array first; a one-line `*_to_wav_bytes` adapter is fine as long as it delegates — never
    call `sf.write` yourself.
 13. **Helpers** — `seed_everything`; staging via `tts_engine_common` if the engine demands a
     file path: `_TEMP_AUDIO_DIR = temp_audio_dir("<slug>_rest_api")`, then `stage_audio()`
     (content-hash name, file *kept* — for engines that cache conditioning by path; deleting
     a shared name races with concurrent requests) or `write_temp_audio()`/`cleanup_temp()`
     (UUID name, per-request cleanup — for one-shot engines). No local WAV encoder: D9.
14. **`__main__`** — `uvicorn.run(app, host=..., port=PORT)`. `HOST` stays a literal
    `os.getenv("<NAME>_HOST", "0.0.0.0")` inside `__main__`, but `PORT` is a module-level
    `PORT = parse_int_setting("<NAME>_PORT", default="7500")` (D11): `tools/serve.py
    --host/--port` sets exactly these two, a test reads the script's AST for both names,
    and reading the port at import is what makes a typo name itself instead of arriving
    as a builtin's `int()` error after `import uvicorn`.

Env var prefix convention: engine name in caps with underscores (`QWEN3TTS_DEVICE`,
`DOTS_TTS_MODEL`), plus `*_HOST` / `*_PORT`. The prefix doesn't follow the engine slug or the
env name (`LUX_TTS`, `INDEXTTS`, `QWEN3TTS_MLX`), which is why an env declares it explicitly
as `env-prefix` (Phase 6).

## Language contract (docs/02-language-handling.md)

The API surface is **fixed** and non-negotiable on every server: `language` is a two-letter
**lowercase** code (`en`, `fr`, …); omitted / `null` / empty / whitespace normalizes to
`en`. If the new engine speaks a different format, the *server* adapts — the client and
the capabilities document never see it:

- **Field**: `language: <Type> | None = Field(DEFAULT_LANGUAGE, description="Two-letter
  language code, …  Omitted or empty defaults to 'en'.")`, where `<Type>` is
  `Literal[tuple(codes)]` (prepend `"auto"` as the first member if the engine offers
  auto-detection — the Qwen3-TTS pattern) or plain `str` when there is no code table.
  Import `DEFAULT_LANGUAGE` and `normalize_language` from `tts_engine_common.language` —
  do not re-implement the contract.
- **Validators**: always a `mode="before"` `_normalize_language` returning
  `normalize_language(v)` (copy verbatim from any current server) — it sees raw
  pre-coercion JSON, so it also rejects non-strings (422, never 500). The `Literal` type
  enforces the enum for free (Chatterbox pattern); for `str` fields add an after-validator
  using `validate_language_code(v)` (OmniVoice: codes only) or
  `validate_language_code(v, allow_auto=True)` (dots.tts: codes + the `"auto"`
  sentinel) — never re-implement the check inline.
- **Mapping table** — if `generate()` wants something other than codes, define a private
  module-level constant and translate at the call site, never in the request model.
  Canonical shapes: Qwen3-TTS's `LANGUAGE_CODE_TO_NAME` (codes as keys, names as values;
  `LANGUAGE_CODES` derived from it) and dots.tts's `_to_engine_language()`
  (`"auto"` → engine sentinel, else `.upper()`). Capabilities' `languages` list contains
  **codes only** (Qwen3 passes `sorted(LANGUAGE_CODES)`).
- **No language support at all** (English-only engine): still keep the field, the
  normalization validator, and `DEFAULT_LANGUAGE` — docs/02 says such engines accept a
  `language` value *without erroring* — pass `languages=None`, and simply don't forward
  the value to the engine.

## Device contract (docs/01 D8)

The grammar of `<NAME>_DEVICE` lives once in `tts_engine_common.devices` (torch-free,
per D7); **probing stays in the server** because only torch can answer "does this box
have that GPU?". Four declarations, in the config block, and no hand-rolled regex,
`startswith("cuda")`, or device-name tuple — `test_device_contract.py` fails any of those:

```python
DEVICE_ENV         = "<NAME>_DEVICE"        # None if the engine has no device knob
DEVICE_SETTING     = os.getenv(DEVICE_ENV, "cuda")   # input to the parser only
DEVICE_FAMILIES    = ("cuda", "mps", "cpu") # what the ENGINE accepts — read its source
DEVICE_ALLOW_INDEX = True                   # False if the engine can't use an ordinal
DEVICE_SPEC        = parse_device(DEVICE_SETTING,
                                  env_var=DEVICE_ENV,
                                  families=DEVICE_FAMILIES,
                                  allow_index=DEVICE_ALLOW_INDEX,
                                  note="<engine-specific reason, if index=False>")
DEVICE             = DEVICE_SPEC.requested  # THE string: engine, /health, /capabilities
DEVICE_ENGINE_RESOLVES = True               # only if the engine picks/falls back itself
```

- `DEVICE`, not `DEVICE_SETTING`, is what everything downstream reads. The parser strips
  surrounding whitespace, so a server that keeps passing the raw env value validates
  `"cuda"` and then hands `" cuda "` to `torch`/`device_map=` — a failure inside the
  model load with a message blaming the engine for a shell's typo. The device contract
  test probes exactly this (`INDEXTTS_DEVICE` is the documented exception: empty means
  "the engine picks", and no device kwarg is forwarded at all).
- `DEVICE_FAMILIES` is the *engine's* capability, never an aspirational list: a family
  no engine can serve is a family the operator can only get wrong (only IndexTTS
  declares `xpu`; the CUDA-only engines declare `("cuda",)`).
- `DEVICE_ALLOW_INDEX = False` **requires** a `note=` in the parse call and a
  `CUDA_VISIBLE_DEVICES` line in the module docstring, both asserted by the contract
  test. Get the evidence from the vendored engine before choosing either way —
  KittenTTS's `if self.device != "cuda": return "cpu"` and LuxTTS's
  `torch.device(device, 0)` are why those two refuse `cuda:1`.
- The existence guard is a one-liner in the server, at **model load** (never import:
  `_bootstrap.py` pins `*_DEVICE=cuda` against a stub torch that reports no GPU, and
  import-time probing would take `/capabilities` down with it):

  ```python
  def _check_device_available() -> None:
      require_cuda_available(DEVICE_SPEC, env_var=DEVICE_ENV,
                             is_available=torch.cuda.is_available,
                             device_count=torch.cuda.device_count)
  ```

  `DEVICE_ENGINE_RESOLVES = True` means *no* such function: the engine's own fallback
  (LuxTTS `cuda` → `mps` → `cpu`) is a working path that a guard would turn into a
  startup crash. The flag exists so the contract test can tell that from an oversight.
- Never rewrite the advertised `device`: an unavailable device is a startup error, and
  `/capabilities` keeps reporting the configured string.

## Phase 3 — Test stub: `impl/tests/stubs/<import_name>/`

Import-only stand-in so the suite runs on a bare dev box:

- `__init__.py`: one-line docstring.
- One file per import path the server uses (e.g. `chatterbox/mtl_tts.py` for `from chatterbox.mtl_tts import ...`).
- **Faithful copies of every engine constant the server imports at module level**
  (sample rate, model tables, language dicts) — the import-time config validation and the
  dynamically built `Literal` depend on them matching the real package. Verify against the
  real engine source, don't guess.
- Class placeholder(s) whose `from_pretrained`/`generate` raise `NotImplementedError`.
- Stubs are appended to `sys.path` last, so on a GPU box the real package always wins.

## Phase 4 — Test file: `impl/tests/test_server_<name>.py`

Copy `test_server_chatterbox.py`'s structure:

- `client` fixture: `TestClient(srv.app)` **without** a context manager — entering it
  would run the lifespan (model load).
- `/capabilities`: exact snapshot match via `helpers.load_snapshot("<slug>_capabilities.json")`
  plus targeted assertions (core fields required, knob defaults, enum == engine's table).
- `/health` + landing page.
- 422 validation battery: unknown field, `{}`, empty text, whitespace-only text, empty
  audio, bad enum member, out-of-range for each numeric field. For boolean fields use
  **non-coercible** values — Pydantic v2 lax mode coerces `"yes"`/`"true"`/`"1"`.
  Don't add per-server "the 422 didn't echo my clip" tests: that contract runs once for
  every server in `impl/tests/test_error_contract.py` (only the oversized-clip path is
  pinned against one real server, in `test_server_omnivoice.py`, because it costs a 10 MB upload).
- Language contract (docs/02): the common battery — 422 for garbage / uppercase /
  full names / non-strings, null/empty → `en`, the capabilities default, and the
  `auto` sentinel per declaration — lives once in `impl/tests/test_language_contract.py`.
  **Register the new server in its `SERVERS` list** (module + auto_allowed flag) and
  it is covered automatically; the per-server suite keeps only engine-specific
  language tests (e.g. enum membership, an unsupported-but-well-formed code).
- 400 pre-flight with a `fake_runtime` fixture (monkeypatch `srv._runtime` to a
  `types.SimpleNamespace(sample_rate=..., device=...)`): undecodable audio, and a
  `helpers.make_wav_bytes(...)` clip shorter than the minimum.
- Machine-dependent device (auto-select engines): compare the snapshot with `device`
  popped from both sides (the dots.tts pattern) and only assert it is in `("cuda", "cpu")`.

## Phase 5 — Registration

1. `impl/tests/_bootstrap.py` — pin the new env vars to the documented defaults
   (`os.environ["<NAME>_DEVICE"] = "cuda"`, `os.environ.pop("<NAME>_MODEL", None)`).
   This file is shared by `conftest.py` and `update_snapshots.py`; keep it in sync with
   the server docstring.
2. `impl/tests/update_snapshots.py` — add `(server_<name>, "<slug>_capabilities.json")` to `ENGINES`.
3. `impl/tests/test_language_contract.py` — add `(server_<name>, <auto_allowed>)` to
   `SERVERS` so the shared docs/02 language-contract battery runs against the new server.
4. `impl/tests/test_versioning_contract.py` — add `server_<name>` to `SERVER_MODULES`
   (an unwired server fails there even if its own suite passes).
5. `impl/tests/test_device_contract.py` — add `server_<name>` to `SERVER_MODULES`.
   A glob test fails on any `impl/server_*.py` missing from that list, so this is not
   optional. The server must express its device posture (the four D8 declarations, or
   `DEVICE_ENV = None` when the engine has no knob) — copy-pasting an old server's
   device check fails here rather than in production.
6. `impl/tests/test_error_contract.py` — add `server_<name>` to `SERVER_MODULES` (same
   glob test). It asserts the server registered `add_validation_error_handler(app)` and
   that no 422 echoes back a `*audio_base64` field the capabilities document advertises —
   so a 422 handler of your own, or none at all, fails here.
7. `impl/tests/test_audio_contract.py` — add `server_<name>` to `SERVER_MODULES` (same
   glob test). It asserts the encoder you call *is* `tts_engine_common.audio.numpy_to_wav_bytes`
   and that the server never writes its own WAV, so a pasted `_numpy_to_wav_bytes` copy —
   fifteen of which used to disagree about NaN — fails here.
8. `impl/tests/test_request_id_contract.py` — add `server_<name>` to `SERVER_MODULES` (same
   glob test). It asserts you mint with `tts_engine_common.new_request_id` **before** the
   handler's first log line, label every request-scoped log line with `[<fid>]`, echo that id
   in the response, and name it in every 500 detail — so minting the `fid` at the end (the
   old fifteen-server shape) fails here.
9. `impl/tests/test_payload_cap_contract.py` and `impl/tests/test_env_config_contract.py`
   — nothing to register (both glob every `impl/server_*.py`), but they read your source
   and they are picky. For the payload cap: `MAX_AUDIO_B64_LEN` must be assigned the imported
   `tts_engine_common.MAX_AUDIO_B64_CHARS` (a private `10_000_000` fails), every
   `*audio_base64` field must carry `max_length=MAX_AUDIO_B64_LEN`, and the comment above
   the alias must open with "Sanity valve for the request payload" and state the duration
   **at a named rate**: `~156 s of 24 kHz 16-bit mono (48 kB/s)`. **Divide, don't type** —
   `pcm_seconds_for_b64_chars(MAX_AUDIO_B64_CHARS, SAMPLE_RATE)`; the fifteen people who
   typed it instead got ten of them wrong, including "~5 min" for 156 s (issue #84).
   For the env knobs: it feeds every knob it finds junk in a subprocess, so a number or a
   flag converted by anything other than `parse_int_setting` / `parse_float_setting` /
   `parse_bool_setting` (D11) — or a `PORT` that is not module-level — fails there.
10. Regenerate and review: `python impl/tests/update_snapshots.py`, then
   `git diff impl/tests/snapshots/`. Never hand-edit a snapshot — capabilities are derived
   from the Pydantic model (D4).
11. Add `impl/server_<name>.md` with engine notes and installation/run instructions.
    Add a **GitHub**: bullet with the upstream repo — the same upstream the pip/clone
    recipe in that doc uses. If no git repo exists, link the Hugging Face model card instead
    in a **HuggingFace**: bullet.
    Follow the pattern of other server-specific markdown files in `impl`. If Phase 6 adds an
    env, include an "Alternative: from a local <Engine> git checkout (uv)" section after the
    pip recipe (model: `impl/server_chatterbox.md`).
12. Docs: add link to engine-specific doc to `impl/README.md` and the root `README.md` Engines list.
   Update `AGENTS.md` which tracks a list and a count of supported engines - add known quirks
   for the new engine if relevant. Use the existing engine entries as a guide; keep it brief.

## Phase 6 — Engine environment: `envs/<engine>/` (optional)

A small virtual uv project that builds a dedicated venv for this one server from a sibling
engine git checkout plus editable `tts-engine-common`, started with
`python3 tools/serve.py <engine>`. Spec and the authoritative step-by-step checklist:
`docs/04-engine-environments.md` → "Adding an environment for another engine". Follow it;
this section only says when to do it and what is easy to get wrong.

**When.** Effectively required if the engine is git-only (LuxTTS), if its PyPI release lags
what the server imports (Chatterbox), or if the engine's own install is a uv venv the
tts-serve deps can't live in (IndexTTS — docs/04 problems 1–2). Recommended when the engine
needs a hardware-specific torch build (aarch64 Linux / cu130). Low value when there's no CUDA
torch at all (Qwen3-TTS MLX). Either way the pip recipe in `impl/server_<name>.md` stays the
default; the env is documented next to it as an alternative.

**Files.** `envs/<engine>/pyproject.toml` and `envs/<engine>/.python-version` — nothing else
is committed (`.venv/` and `uv.lock` are gitignored). `<engine>` is the lowercase engine name,
which is what users type after `tools/serve.py`. Start by copying whichever of the two
existing envs matches the engine's torch setup (see canonical references above).

**Easy to get wrong** (docs/04 has the reasons):
- Torch pins go in `override-dependencies`, **never** `constraint-dependencies` — uv also
  applies the checkout's own `tool.uv.sources`, and only an override replaces them.
- `torch` and `torchaudio` must be listed as direct dependencies, or their index sources
  don't apply.
- Reuse the engine's own index names, and declare every PyTorch index `explicit = true`.
- `[tool.tts-serve]` needs both `server = "impl/server_<name>.py"` and
  `env-prefix = "<NAME>"` matching the server's `<NAME>_HOST` / `<NAME>_PORT`.
  `tools/tests/test_serve.py::test_committedEnvs_eachNameAnExistingServerScriptAndItsEnvPrefix`
  fails otherwise.
- The env never replaces the Phase 3 stub: the test suite doesn't use envs. And torch stays
  out of `tts-engine-common` (D7).

**Verify on a real box** (docs/04 step 5): `python3 tools/serve.py <engine> --port 7501`
syncs and starts (`--list` then shows `ready`); `envs/<engine>/.venv/bin/python` imports torch
at the expected version with CUDA where expected, and imports the engine from the checkout;
the live `/capabilities` matches the committed snapshot (except `device` for auto-select
engines); `tools/speak.py` synthesizes audio.

**Record it.** Add a dated implementation section to docs/04 (what was verified, decisions
taken — like the OmniVoice and Chatterbox records), update its "Done so far" line and
candidates table, and list the new directory in the `envs/` bullet of `AGENTS.md`.

## Verify

```bash
# works with no torch/GPU/engine installed; tools/tests/ includes the committed-env check
python -m pytest tts-engine-common/tests/ impl/tests/ tools/tests/
```

On a GPU box with the engine installed (or its Phase 6 env), also start the server and
synthesize with `tools/speak.py` — the suite never exercises a real model.

## Gotchas

- Sample rate: the current servers already use three rates — 24 kHz (most), 48 kHz
  (dots.tts, LuxTTS, VoxCPM), 22.05 kHz (IndexTTS) — always read the engine's own constant.
- `tts-engine-common` must stay torch-free — never import engine or torch symbols there (D7).
- Language: the API speaks two-letter lowercase codes (docs/02); engine-internal formats
  (names, uppercase codes, auto-detection sentinels) stay in a private mapping inside the
  server. `schema_version` is 2 *because of* this contract — don't "fix" a server back to
  accepting names or free-form, and don't hand-edit the language entries in a snapshot.
- If the engine's in-context mode hard-requires a transcript: when the engine itself offers
  a transcript-free mode (Qwen3-TTS's speaker-embedding-only mode), fall back to it when
  `reference_text` is omitted; otherwise make `reference_text` required (422 without it),
  as faster-qwen3-tts and Qwen3-TTS MLX do. Never invent a fallback the engine doesn't have.
- If the engine transcribes the reference itself (OmniVoice's Whisper path), note the lazy
  ASR-model load in the `reference_audio.note` and the docstring.
- The stub `numpy` exists to satisfy pytest's own introspection; if a cross-suite run dies
  with `AttributeError: module 'numpy' has no attribute ...`, see `stubs/numpy/__init__.py`.
