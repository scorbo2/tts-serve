# TTS Server Generification — Development Plan

Status: **Finalized**
Date: Written 2026-08-30; released as v1.0 2026-09-10
Scope: Four TTS REST servers supported by the old code (Chatterbox, OmniVoice, Qwen3-TTS, dots.tts) and two more supported by this new code (fasterQwen3TTS, IndexTTS)
Clients: `speak.py` example command-line script (bundled in this repo), `TalkWithMe` application (external project)

---

## 0. TL;DR — Key Decisions

| # | Decision | Rationale |
|---|----------|-----------|
| D1 | **Keep the custom per-engine servers.** Do not adopt a universal TTS API standard. | The only de facto standard (OpenAI `/v1/audio/speech`) has a 4-parameter surface; it solves basic portability but nothing about discoverability of engine-specific knobs. |
| D2 | **Stable core contract**: `text` (+ `audio_base64` where the engine clones). Everything else is engine-declared. | The LCM approach failed because an engine's interesting knobs live *outside* the LCM by definition. A universal superset schema would be a swamp of N/A fields. |
| D3 | **`GET /capabilities` per engine**, returning machine-readable parameter metadata (type, bounds, step, enum, default, description, UI group). Unversioned path; version lives in the body (`schema_version`). | Matches the existing unversioned `/health` + `/synthesize` paths; body versioning means no path breakage when the doc evolves. |
| D4 | **Capabilities doc is derived from the Pydantic request model** (`model_json_schema()`), with a small per-server override map for UI sugar (`step`, `group`, `advanced`). | Single source of truth: the same object that validates `/synthesize` produces the discovery doc, so they cannot drift. |
| D5 | **`extra="forbid"` on all request models.** | Pydantic's default silently *drops* unknown fields — i.e., sending `exaggeration` to the OmniVoice server vanishes without a trace. We want loud 422s that name the offending field. |
| D6 | **Client renders engine-specific options generically from metadata** (number→slider, enum→select, …). Zero per-engine UI code. | This is the actual fix for "impossible to slot unique features into the UI." |
| D7 | **Shared package `tts-engine-common`** (pure fastapi + pydantic, no torch) installed into all four servers. | Kills the copy-paste divergence that produced the OmniVoice-paste bugs. One version, independently testable. |
| D8 *(amended 2026-11-14)* | **Device-string grammar is shared; device probing is not.** `tts_engine_common.devices.parse_device()` validates `<family>` / `<family>:<index>` at import time; the `torch.cuda` availability/ordinal check stays in each server and runs at model-load time. | Twelve servers hand-rolled the same grammar three different ways, and none checked that an accepted `cuda:<index>` exists — a typo or an out-of-range GPU index bought a multi-GB checkpoint download before a C++ assert. Grammar needs no torch (D7); probing does. §5.1. |
| D9 *(added 2026-11-28)* | **The output WAV encoder is shared** (`tts_engine_common.audio.numpy_to_wav_bytes`); the engine-specific tensor → numpy hop stays in each server. NumPy/soundfile are imported *inside* the function bodies, so importing the package still needs neither. | Fifteen servers carried fifteen copies of "clip to [-1, 1], hand to soundfile", and exactly one of them had learned that `np.clip(nan)` is still `nan` and that libsndfile writes non-finite floats at digital full scale — so fourteen servers shipped a codec hiccup as full-scale clicks. Same disease as D7/D8: share the mechanism, keep the shape local. §5.2. |
| D10 *(added 2026-11-28)* | **The `fid` is minted at request entry** (`tts_engine_common.new_request_id()`, first statement of `synthesize()`), prefixes every log line that request writes, and closes every 500 detail it raises. | Fifteen servers minted the id in the `SynthesisResponse(...)` call at the end, so under concurrency the `Synthesizing:` / `Synthesis complete:` blocks were unattributable and a 500 named no request. Minting is the whole fix; the contract test pins the ordering. §5.3. |
| D11 *(added 2026-12-08)* | **Numeric and boolean environment knobs are parsed by one shared helper** (`tts_engine_common.settings.parse_int_setting` / `parse_float_setting` / `parse_bool_setting`); the *range* opinion stays with the server that owns the knob. | A mistyped `LUX_TTS_THREADS` died inside `int()` reporting only the value, and four hand-rolled copies of the flag vocabulary — BreezeBlue's, Ming3TTS's and two inline in IndexTTS — read anything they did not recognise as "off", so `MING3_TTS_TEXT_NORMALIZATION=enabled` came up healthy and un-normalized. Grammar is one line nobody argues about; per-engine ranges are not. §5.4. |

---

## 1. Problem

We previously ran four TTS engines behind hand-rolled FastAPI servers, each with a different generation-parameter surface (e.g. Chatterbox: `exaggeration`, `cfg_weight`, `language`; OmniVoice: `guidance_scale`, `speaker_scale`, `ode_method`, `num_steps`). The client app today speaks a lowest-common-denominator API. Result:

- Engine-unique features are unreachable from the app, or
- They get bolted onto the shared schema ad hoc, polluting every other engine's contract, or
- Fields silently disappear (Pydantic `extra="ignore"` default) when a request lands on the "wrong" engine.

We need each engine to **advertise** its unique configuration surface in a machine-readable, stable way, so the app can render the right options for whichever engine it is connected to — without per-engine UI code and without a shared request schema.

This is the classic *capability discovery / negotiation* pattern (LLM inference servers: OpenAI-compatible core + vendor extras; OpenTelemetry: namespaced vendor attributes; SDP negotiation). It is a solved problem; we just need to implement it.

## 2. Goals / Non-Goals

**Goals**
1. Any engine's full parameter surface is discoverable at runtime, no app redeploy.
2. App renders per-engine options generically from metadata.
3. Discovery doc cannot drift from actual request validation (single source of truth).
4. Misrouted/unknown fields fail loudly at the HTTP boundary.
5. Server-side upgrade path that never bricks the app (versioning + forward-compat rules).

**Non-Goals**
- A universal TTS parameter standard across engines.
- Rewriting the app's request path (it keeps POSTing top-level fields to `/synthesize`).
- Third-party client support via an `extra: dict` passthrough bag (revisit only if an uncontrolled client appears).
- OpenAI-compatible endpoint (tracked as optional M5; it does not serve any goal above).

## 3. Design

### 3.1 Stable core contract

The only fields the app may *assume* exist:

| Field | Type | Present when |
|---|---|---|
| `text` | string | always (required) |
| `audio_base64` | string | `capabilities.reference_audio.required == true` |
| `language` | string (enum) | `capabilities.languages` is non-null |
| `seed` | integer | listed in `capabilities.parameters` |

*The `language` row above is superseded by [docs/02-language-handling.md](02-language-handling.md): two-letter lowercase codes, null/empty → `en`, the `auto` sentinel where supported, `schema_version` 2.*

Response core (already near-uniform across servers; **freeze it**): `audio_base64`, `sample_rate`, `seed` (echoed), `time_used`, `rtf`, plus engine extras (`fid` — minted at request entry, see §5.3 — and e.g. `num_steps`, `finished`, `stopped`).

Note the deliberately small core: `language` is *not* core (Chatterbox Turbo/Nano are English-only), `seed` is *not* core (declare it, don't assume it). The app must treat everything beyond `text` as "render if advertised."

### 3.2 Capability discovery

Each server exposes:

```
GET /capabilities  ->  200 application/json   (static after startup; safe to cache)
```

The document (spec in §4) contains engine identity, output audio facts (sample rate, watermarking), reference-audio requirements, supported languages, and the full parameter table.

### 3.3 Single source of truth

The parameter table is **derived** from the server's Pydantic request model:

- `model_json_schema()` already carries `type`, `minimum`/`maximum`, `exclusiveMinimum`, `enum`, `minLength`/`maxLength`, `default`, `description` for every `Field(...)`.
- A normalizer maps JSON-Schema → `ParamSpec`, including the `int | None` case (`anyOf: [integer, null]`).
- A per-server **override map** layers on UI sugar the schema can't express (`step`, `group`, `advanced`).

```python
OVERRIDES = {
    "seed":         {"group": "common"},
    "exaggeration": {"step": 0.05, "advanced": False},
    "min_p":        {"step": 0.01, "advanced": True},
}
doc = build_capabilities(SynthesisRequest, engine="chatterbox",
                         overrides=OVERRIDES, **ENGINE_META)
```

Startup guard: assert every override key exists in the model's fields (the one realistic drift vector). The rest is structurally drift-proof.

### 3.4 Strictness

```python
class SynthesisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
```

Consequence: a field the engine doesn't know → `422` naming the field. **Pre-work:** audit existing app payloads for fields already being silently dropped today (expected: none, since the app renders from the same LCM — but verify, because this is the one change with teeth).

#### 3.4.1 Loud, but not loquacious: 422 bodies are redacted (issue #78)

Strictness has a billing side. Pydantic v2 attaches the *submitted input* to
every validation error, and for `missing`, `extra_forbidden` and model
(cross-field) errors that input is the **entire request body** — which on these
servers routinely means a multi-megabyte base64 voice clip. Measured before the
fix: a 9,066,706-byte request rejected for a typo returned a 9,066,923-byte
response re-transmitting the user's reference recording.

So D5 stands unchanged (typos still 422, still named), and the response side is
redacted once, in the shared package:

```python
# impl/server_<engine>.py, next to the app construction
from tts_engine_common import add_validation_error_handler

add_validation_error_handler(app)   # replaces FastAPI's echoing 422 handler
```

Policy: `audio_base64` / `*_audio_base64` inputs are counted, never echoed
(`<3840060 chars omitted>`); other oversized strings get a 200-char preview that
states the real length; dict/list inputs are *walked* (a clip inside a body echo
is the case a name-only check misses); `inf`/`nan` are spelled out (Starlette
cannot serialize them, which turned a client's 422 into a server 500); and the
error list is capped at 100 with a `too_many_errors` note. `loc`, `msg`, `type`
and `ctx` are never touched — a 422 that cannot be acted on pushes clients back
to guessing at the schema.

`impl/tests/test_error_contract.py` asserts all of this against every registered
server, including that each app's `RequestValidationError` slot holds *the*
shared handler (which is why the handler is a single module-level function
rather than a per-app closure). Do **not** add a `schema_version` bump for this:
the request vocabulary is unchanged and only error-body `input` values shrank.

### 3.5 Versioning & forward compatibility

- Additive changes (new parameter, new optional doc field, new enum value): **no** `schema_version` bump. App rules: ignore unknown doc *fields*; render unknown *widget types* via the raw-JSON escape hatch (§4.3).
- Breaking changes (rename/remove parameter, change type or semantics): **bump** `schema_version`. App on unrecognized version: fall back to minimal mode (`text` + `audio_base64` only) and display "server contract vN — app supports up to vM."

## 4. Capabilities Document Spec (v1)

### 4.1 Example (Chatterbox Multilingual V3)

```json
{
  "schema_version": 1,
  "engine": "chatterbox",
  "model": "chatterbox-multilingual-v3",
  "device": "cuda",
  "sample_rate": 24000,
  "watermarked": true,
  "endpoint": "/synthesize",
  "reference_audio": {
    "required": true,
    "formats": ["wav", "mp3", "ogg", "flac"],
    "min_duration_s": 2.0,
    "max_duration_s": null,
    "note": "First 10 s used for speaker conditioning; clip longer and it is truncated."
  },
  "languages": ["ar","da","de","el","en","es","fi","fr","he","hi","it","ja","ko",
                "ms","nl","no","pl","pt","ru","sv","sw","tr","zh"],
  "parameters": [
    { "name": "text",           "type": "string",  "default": null,
      "min_length": 1, "group": "common",
      "description": "Text to synthesize." },
    { "name": "audio_base64",   "type": "string",  "default": null,
      "max_length": 10000000, "group": "common",
      "description": "Reference voice sample (base64). ~10 s recommended." },
    { "name": "language",       "type": "string",  "default": null,
      "enum": ["ar","da","de","el","en","es","fi","fr","he","hi","it","ja","ko",
               "ms","nl","no","pl","pt","ru","sv","sw","tr","zh"],
      "group": "common", "description": "Language code. Omit to skip the language tag." },
    { "name": "seed",           "type": "integer", "default": null,
      "min": 1, "max": 1000, "group": "common",
      "description": "Random seed for reproducibility. Random if omitted." },
    { "name": "exaggeration",   "type": "number",  "default": 0.5,
      "min": 0.0, "max": 2.0, "step": 0.05, "group": "engine",
      "description": "Expression/energy boost. ~0.5 general use, ~0.7+ dramatic." },
    { "name": "cfg_weight",     "type": "number",  "default": 0.5,
      "min": 0.0, "max": 1.0, "step": 0.05, "group": "engine",
      "description": "CFG weight. ~0.3 for fast-talking refs or to reduce accent bleed." },
    { "name": "temperature",    "type": "number",  "default": 0.8,
      "min": 0.0, "max": 2.0, "step": 0.05, "group": "engine", "advanced": false },
    { "name": "repetition_penalty", "type": "number", "default": 1.2,
      "min": 1.0, "max": 2.0, "step": 0.05, "group": "engine", "advanced": true },
    { "name": "min_p",          "type": "number",  "default": 0.05,
      "min": 0.0, "max": 1.0, "step": 0.01, "group": "engine", "advanced": true },
    { "name": "top_p",          "type": "number",  "default": 1.0,
      "min": 0.0, "max": 1.0, "step": 0.01, "group": "engine", "advanced": true }
  ]
}
```

*The `language` entry in this v1 example predates docs/02 (it shows `"default": null`, "Omit to skip the language tag."); under the current contract it is `"default": "en"`, with null/empty normalized to `en`.*

### 4.2 Field reference

Top level:

| Field | Type | Notes |
|---|---|---|
| `schema_version` | int | Bumped only for breaking changes (§3.5). |
| `engine` | string | Stable slug: `chatterbox`, `omnivoice`, `qwen3-tts`, … Used by app for profile caching. |
| `model` | string | Human-readable loaded-model label (e.g. `chatterbox-multilingual-v3`). |
| `device` | string | `cuda` / `cpu` / `mps` / `mlx`. Informational. |
| `sample_rate` | int | **Output** sample rate. App resamples downstream if it needs a uniform rate. |
| `watermarked` | bool | Output carries a neural watermark (Chatterbox: PerTh). App should surface this to end users. |
| `endpoint` | string | Synthesis path (`/synthesize`). |
| `reference_audio` | object | See below. `null` for engines that don't take a reference clip. |
| `languages` | string[] \| null | ISO-ish codes; `null` = engine is language-agnostic or single-language with no tag. |

`reference_audio`: `required` (bool), `formats` (string[]), `min_duration_s` / `max_duration_s` (number \| null), `note` (string).

`parameters[]` (`ParamSpec`):

| Field | Type | Notes |
|---|---|---|
| `name` | string | Exact request-body field name. |
| `type` | `string` \| `integer` \| `number` \| `boolean` \| `array` | |
| `default` | any \| null | Model default; `null` = no default (required or random). |
| `min` / `max` / `step` | number \| null | `step` from override map (JSON schema has no step). |
| `min_exclusive` / `max_exclusive` | bool, default false | Whether the bound **excludes** its own value — a Pydantic `gt=`/`lt=`, which the JSON schema renders as `exclusiveMinimum`/`exclusiveMaximum` rather than `minimum`/`maximum`. When true, a widget's floor/ceiling must sit strictly *inside* the bound: offering the bound itself invites a `422` (see issue #95 — six engines divide their logits by `temperature`, and Hugging Face's `TemperatureLogitsWarper` rejects `0` outright, so `temperature: 0` was a documented-looking `min: 0.0` that always failed). Additive field: clients that ignore it behave exactly as before. |
| `enum` | string[] \| null | For `string` params (e.g. `language`). |
| `min_length` / `max_length` | int \| null | For `string` params. |
| `item_type` / `min_items` / `max_items` | … \| null | For `array` params: flat scalar item type and item-count bounds. Nested arrays / object items are rejected at import (`DerivationError`). |
| `item_labels` | string[] \| null | For **fixed-size** `array` params (`min_items == max_items`): one non-empty display label per item, in order. From the per-server override map (the JSON schema cannot express display labels). Enforced at import: non-array, variable-size, or wrong-length labels are a construction error. |
| `description` | string | Rendered as tooltip/help text. Keep user-facing quality. |
| `group` | `common` \| `engine` | `common` = core-vocabulary field, app uses its polished widget; `engine` = rendered generically. |
| `advanced` | bool, default false | App collapses `true` params behind an "Advanced" disclosure. |

### 4.3 UI rendering rules (app side)

| ParamSpec shape | Widget |
|---|---|
| `integer` + `min`/`max`, small range | slider (step 1) |
| `number` + `min`/`max` + `step` | slider |
| `number` without `step` | number input |
| `string` + `enum` | select (default = "not set" option when `default: null`) |
| `boolean` | toggle |
| `string` plain | text input |
| `array` + scalar `item_type` | list input (repeatable per-item inputs); app may special-case well-known shapes (e.g. fixed-size numeric vectors → one labeled row per item, using `item_labels` when present) |
| anything unrecognized | **raw-JSON escape hatch** (forward-compat rule, §3.5) |

When `min_exclusive` / `max_exclusive` is true, do not offer the bound itself as
a selectable value — clamp a slider's range to the next representable step
inside it, or render the bound as excluded text. The server rejects it with a
`422`, and a widget that invites the user into a guaranteed error is worse than
one that shows a slightly narrower range.

## 5. Shared Package: `tts-engine-common`

**Dependencies: `fastapi`, `pydantic>=2`. Nothing else — no torch, no engine libs.** (Keeps install light, import side-effect-free, trivially testable on any dev box.)

Suggested layout (separate small repo; each server's venv installs it by path or git ref — *open question Q2*):

```
tts-engine-common/
  pyproject.toml
  src/tts_engine_common/
    __init__.py          # re-exports
    models.py            # ParamSpec, Capabilities, ReferenceAudioSpec
    derive.py            # build_capabilities(), JSON-schema normalizer
    route.py             # capabilities_endpoint(doc) -> FastAPI route factory
    errors.py            # add_validation_error_handler(app) — redacted 422 bodies
    core.py              # CORE_FIELDS = {"text", "audio_base64", "language", "seed"}
  tests/
    test_derive.py       # mapping table tests (incl. anyOf-optional, enum, bounds)
    test_route.py        # endpoint returns 200 + exact doc
    test_contract.py     # doc fields ⊆ model fields; override keys ⊆ model fields
```

API sketch:

```python
# models.py
class ParamSpec(BaseModel):
    name: str
    type: Literal["string", "integer", "number", "boolean", "array"]
    default: Any = None
    description: str = ""
    min: float | None = None
    max: float | None = None
    step: float | None = None
    enum: list[str] | None = None
    min_length: int | None = None
    max_length: int | None = None
    item_type: Literal["string", "integer", "number", "boolean"] | None = None
    min_items: int | None = None
    max_items: int | None = None
    item_labels: list[str] | None = None   # fixed-size arrays only; see §4.2
    group: Literal["common", "engine"] = "engine"
    advanced: bool = False

class Capabilities(BaseModel):
    schema_version: int = 1
    engine: str
    model: str
    device: str
    sample_rate: int
    watermarked: bool
    endpoint: str
    reference_audio: ReferenceAudioSpec | None
    languages: list[str] | None
    parameters: list[ParamSpec]

# derive.py
def build_capabilities(
    request_model: type[BaseModel],
    *,
    engine: str,
    overrides: dict[str, dict] | None = None,
    **meta,                      # model, device, sample_rate, watermarked,
) -> Capabilities:               # endpoint, reference_audio, languages
    """Project the Pydantic request schema into the capabilities doc.
    Raises ValueError on unknown override keys (drift guard)."""

# route.py
def capabilities_endpoint(doc: Capabilities) -> Callable:
    """Returns an async route handler serving the doc with Cache-Control: max-age=300."""
```

## 6. Per-Server Integration

### 6.1 Chatterbox (reference implementation)

Changes to `server_chatterbox.py` (all additive, ~30 lines):

```python
from pydantic import ConfigDict
from tts_engine_common import build_capabilities, capabilities_endpoint

class SynthesisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")   # D5 — the only behavioral change
    # ... fields unchanged ...

CAPABILITIES = build_capabilities(
    SynthesisRequest,
    engine="chatterbox",
    model=MODEL_LABEL,
    device=DEVICE,
    sample_rate=24_000,            # S3GEN_SR; known pre-load, no runtime dependency
    watermarked=True,              # PerTh, applied inside the library
    endpoint="/synthesize",
    reference_audio={"required": True,
                     "formats": ["wav", "mp3", "ogg", "flac"],
                     "min_duration_s": MIN_PROMPT_DURATION_S,
                     "max_duration_s": None,
                     "note": "First 10 s used for speaker conditioning."},
    languages=list(SUPPORTED_LANGUAGES),
    overrides={
        "seed": {"group": "common"},
        "language": {"group": "common"},
        "text": {"group": "common"},
        "audio_base64": {"group": "common"},
        "exaggeration": {"step": 0.05},
        "cfg_weight": {"step": 0.05},
        "temperature": {"step": 0.05},
        "repetition_penalty": {"step": 0.05, "advanced": True},
        "min_p": {"step": 0.01, "advanced": True},
        "top_p": {"step": 0.01, "advanced": True},
    },
)

app.add_api_route("/capabilities", capabilities_endpoint(CAPABILITIES),
                  methods=["GET"], tags=["System"])
```

### 5.1 Device strings: one grammar, probing stays local (D8)

Twelve servers read a `<PREFIX>_DEVICE` env var, and between them hand-rolled
three different grammars (`startswith("cuda")`, tuple membership, a full regex);
only the regex camp checked the string properly. Four accepted `cuda:<index>`,
eight rejected it, and no server checked that the index it accepted actually
exists — so `AUDIO8_TTS_DEVICE=cuda:9` downloaded 6.8 GB of weights before
FlashAttention threw a C++ `device_name` assert, and `BREEZEBLUE_DEVICE=cuda:5`
passed the server's `startswith("cuda")` and died inside the engine. The two
failure classes are independent, and D8 keeps them independent:

- **Grammar** (does the string *name a device*?) needs no torch, no GPU, no
  engine — so it lives in `tts_engine_common.devices` and runs at import.
- **Availability** (does that device *exist*?) needs torch — so it stays in the
  server, per D7. The shared helper takes the probes as arguments
  (`is_available`, `device_count`) and short-circuits for non-CUDA families, so
  a CPU-only box never imports torch just to be told `cpu` is fine.

Every server declares its device surface as data next to its other env config:

```python
DEVICE_ENV         = "QWEN3TTS_DEVICE"      # None for engines with no knob at all
DEVICE_SETTING     = os.getenv(DEVICE_ENV, "cuda")   # input to the parser only
DEVICE_FAMILIES    = ("cuda", "mps", "cpu") # this engine's own device grammar
DEVICE_ALLOW_INDEX = True                   # `<family>:<index>` accepted?
DEVICE_SPEC        = parse_device(DEVICE_SETTING, env_var=DEVICE_ENV,
                                  families=DEVICE_FAMILIES)
# capabilities/health and the engine call all read DEVICE -- the parsed
# spelling of what the operator asked for, never the raw env value:
DEVICE = DEVICE_SPEC.requested

def _check_device_available() -> None:
    """Existence check; called at model-load time, before the checkpoint load."""
    require_cuda_available(DEVICE_SPEC, env_var=DEVICE_ENV,
                           is_available=torch.cuda.is_available,
                           device_count=torch.cuda.device_count)
```

(`require_cuda_available` takes the probes as callables rather than importing
torch — that is how a torch-free package asks a torch question, and how a test
pins a fake GPU count without a GPU. The grammar also refuses an index on a
family that has none: `cpu:0` and `mps:0` are grammar errors here, not a torch
surprise halfway through a model load. And note which string the servers use
afterwards: `DEVICE`, the parsed one. Stripping whitespace is deliberate —
env files and shell quoting produce it — so validating `"cuda"` while handing
`" cuda "` to `device_map=` would put the failure back inside the model load,
with a message blaming the engine for the shell's typo.)

Two flags keep the exceptions in the open instead of in twelve separate opinions:

- `DEVICE_ENGINE_RESOLVES = True` marks the servers that deliberately do **not**
  probe (`chatterbox`, `luxtts`): their engines test availability themselves —
  LuxTTS falls back `cuda` → `mps` → `cpu` on its own — and a server-side guard
  would turn a working fallback into a startup crash.
- `DEVICE_ALLOW_INDEX = False` marks the three servers that refuse `cuda:1`
  (`chatterbox`, `luxtts`, `kittentts`): the engine behind them treats the
  device as a family string and would otherwise mis-run an index silently. This
  is vendored-code evidence, not caution — LuxTTS's loader does
  `params.device = torch.device(device, 0)` (model pinned to GPU 0, Whisper
  handed the raw string), and KittenTTS's `speaker.py` opens
  `if self.device != "cuda": return "cpu"` (so `cuda:1` means "run the
  transcriber on CPU"). `CUDA_VISIBLE_DEVICES` is the supported way to pick a
  GPU for those three, and each server's docstring and `.md` say so.

Both flags are capability-as-data so `impl/tests/test_device_contract.py` can
tell a deliberate exception from an oversight.

The order of the two checks matters. The grammar runs at import: a typo is
reported before any weight download, and `/capabilities` on a CPU-only box keeps
answering. The probe runs at model-load: the pinned test env (`_bootstrap.py`
pins `*_DEVICE=cuda` against a stub torch that reports no GPU) still gets a 200
from `/capabilities`. Both happen **before** the checkpoint load — that is the
whole point.

### 5.2 Output encoding: one WAV encoder, fifteen servers (D9)

Every server ends `/synthesize` the same way: turn the engine's float waveform
into 16-bit PCM WAV bytes and base64 them. That was copy-pasted fifteen times,
and the copies had already drifted — twelve were identical, IndexTTS's did not
clamp at all (it clamped upstream instead), and only Audio8 had been measured.

The measurement is the reason for the hoist. A clip is **not** a sanitise:

```python
np.clip(np.array([float("nan"), float("inf"), 1.5]), -1.0, 1.0)
# array([nan, inf, 1.0])   <- the NaN and the infinity sailed straight through
```

and libsndfile writes non-finite floats at digital full scale (measured on a GPU
box: `nan → -32768`, `+inf → +32767`). One NaN from a decoder therefore reached
the client as a pair of maximum-volume clicks — and on fourteen of the fifteen
servers, the `np.clip` in the encoder looked like a guard while doing nothing.

The mechanism now lives once in `tts_engine_common.audio`:

```python
# tts_engine_common.audio  (imported by every server)
def sanitize_audio_samples(samples):      # NaN -> silence, ±inf -> ±1, then clamp
def numpy_to_wav_bytes(audio_array, sample_rate) -> bytes:   # sanitize + PCM_16 WAV
```

and each server keeps only the part that needs its engine's libraries:

```python
# the ordinary case: the engine already handed back a numpy array
audio_bytes = numpy_to_wav_bytes(audio_array, sample_rate)

# dots.tts keeps a one-line adapter, because torch is not welcome in this package
def _tensor_to_wav_bytes(audio_tensor: torch.Tensor, sample_rate: int) -> bytes:
    return numpy_to_wav_bytes(audio_tensor.float().cpu().squeeze().numpy(), sample_rate)
```

**How this squares with D7 ("no engine deps, installs light").** It does not
argue with it, it routes around it: `audio.py` imports NumPy and soundfile
*inside* the function bodies, so `import tts_engine_common` still works on a
box with neither installed — only a server that is answering a real synthesis
request needs them (every server installs soundfile already; NumPy arrives with
torch). `pyproject.toml` declares them as the optional `audio` extra so the
relationship is honest, and `tts-engine-common/tests/test_audio.py` probes the
claim in a subprocess with both libraries blocked.

`impl/tests/test_audio_contract.py` keeps all fifteen servers wired: the name a
server encodes with must *be* the shared function (identity — the same trick the
422 handler uses, see §3.4.1), the server must actually call it, no server may
`sf.write(...)` its own WAV, and any `*_to_wav_bytes` helper it keeps (dots.tts's
adapter) must delegate. The encoder's arithmetic is tested where it lives,
against real NumPy and libsndfile, in `tts-engine-common/tests/test_audio.py`.

### 5.3 Request identity: one `fid` per request, minted at entry (D10)

Every server's response has always carried a `fid`, and every server minted it
in the `SynthesisResponse(...)` call — after the generation, after both of its
own log lines. The servers are sync handlers, so FastAPI runs them on a
threadpool and four clients in flight produce four *unlabelled*
`Synthesizing:` / `Synthesis complete:` blocks, in an order nobody can
reconstruct, and a 500 whose traceback the client cannot see names no request
at all (issue #82).

The id is now minted on the first line of `synthesize()` and used three ways:

```python
from tts_engine_common import new_request_id

def synthesize(req: SynthesisRequest) -> SynthesisResponse:
    fid = new_request_id()                     # 1. before anything can log
    ...
    logger.info("[{}] Synthesizing: seed={}, text_len={}", fid, seed, len(req.text))
    ...
    logger.info("[{}] Synthesis complete: {:.1f} s wall-clock, ...", fid, time_used)
    return SynthesisResponse(..., fid=fid, ...)          # 2. the client's copy
    # except Exception as exc:
    #     logger.error("[{}] Synthesis failed: {}", fid, exc, exc_info=True)
    #     raise HTTPException(status_code=500, detail=f"{exc} [fid {fid}]")  # 3.
```

So the id a client holds, the prefix on every line the request wrote, and the
suffix of any 500 it caused are one string: `grep "$(the fid I got back)"
server.log` returns exactly that request's block, including the engine's own
warnings if the server threads `fid` into its pre-flight helpers (LuxTTS does).

Boundaries, deliberately:

* **422s carry no fid.** A rejected body never reaches the handler, so there is
  no request id to name; the redacted error list (§3.4.1) is the correlation
  there. Same for a 400 raised *before* the mint — which no server does any
  more, since the mint is the first statement.
* **The global `Exception` handler carries no fid.** It catches what escapes a
  handler (`/health`, `/capabilities`, or a bug in the handler's own plumbing),
  and by then the request's id is out of scope. Every 500 raised *inside*
  `synthesize()` names one, which is what the contract test checks.
* **Engines with their own request ids keep them, second.** dots.tts's runtime
  returns a `fid` in its result dict and Breeze TTS 2 takes a `request_id`; both
  now receive *ours* (Breeze forwards it as the engine's request id, so the
  engine's log lines correlate too). An engine id that arrives with the result
  is exactly the thing that could not label the request that caused it.

Not a `SCHEMA_VERSION` bump: `fid` was already in every response, and only its
provenance changed (plus an additive suffix on 500 details — no client may
match an error's text against a template anyway).
`impl/tests/test_request_id_contract.py` pins the whole thing per server: the
shared minter is imported by identity, the mint precedes every request-scoped
log line and the response, every request-scoped line opens with `[<fid>]` and
passes `fid` first, the response echoes the minted id, `uuid` appears in no
server module, and every 500 detail names the id.

### 5.4 Environment knobs: one grammar, ranges stay local (D11)

Every server reads a port, and several read a thread count, a gain or a feature
flag. Until issue #100 each of those conversions belonged to the server, which
produced the two failure modes worth keeping in mind when adding an engine:

```python
# impl/server_luxTTS.py, before:
THREADS = int(os.getenv("LUX_TTS_THREADS", "4"))
# $ LUX_TTS_THREADS=abc python impl/server_luxTTS.py
# ValueError: invalid literal for int() with base 10: 'abc'
#   ^ names the value; the variable appears only because the traceback happens
#     to echo the source line -- which is also how the test guarding this passed

# impl/server_ming3TTS.py, before:
def _parse_bool_env(raw: str) -> bool:
    return raw.strip().lower() in ("1", "true", "yes", "on")
# $ MING3_TTS_TEXT_NORMALIZATION=enabled   ->  False.  No error, no warning, and
#   requests come back un-normalized.  A config parser must not answer "off".
```

The grammar is now shared, and takes the *variable name* rather than its value
so the message can name it:

```python
from tts_engine_common import parse_bool_setting, parse_int_setting

# the documented default stays visible as text, at the call site:
THREADS = parse_int_setting("LUX_TTS_THREADS", default="4")
TEXT_NORMALIZATION = parse_bool_setting("MING3_TTS_TEXT_NORMALIZATION", default="1")

# ValueError: LUX_TTS_THREADS must be a whole number, got 'abc'
# ValueError: MING3_TTS_TEXT_NORMALIZATION must be one of '1', 'true', 'yes',
#             'on', '0', 'false', 'no', 'off', got 'enabled'
```

Deliberate boundaries, the same split D8 uses:

* **Grammar here, ranges there.** `parse_int_setting` accepts `-1`; whether
  `LUX_TTS_THREADS` may be zero is LuxTTS's business and is checked beside the
  knob it describes (`server_luxTTS.py`), exactly as `server_velvetVoice.py`
  checks its gain is finite and positive after `parse_float_setting` handed it a
  float. Device availability stays in the servers for the same reason.
* **The flag vocabulary is one list, and it is exhaustive.** `1/0`, `true/false`,
  `yes/no`, `on/off`, case- and whitespace-insensitive. A server may not accept a
  narrower set any more: `POCKET_TTS_QUANTIZE` used to allow only `0`/`1`, and an
  operator who typed `yes` got a startup error naming the variable — which is the
  wrong direction of surprising, so its vocabulary was widened instead.
* **Empty is not the default.** `FOO=` in an env file is reported rather than
  read as unset; the two are different mistakes.
* **Ports are read at import.** Every server now holds `PORT =
  parse_int_setting("<PREFIX>_PORT", default="7500")` at module level, so
  `--port` typos name themselves before `import uvicorn`. It also puts the knob
  where an import-time test can see it: the old parse sat inside
  `if __name__ == "__main__":`, past an `import uvicorn` that no GPU-free box
  even has, so nothing in the suite could ever have reached it.

Not a `SCHEMA_VERSION` bump: no request, response or capabilities field moved
(the committed snapshots are byte-identical), and the only contract an operator
can observe is that a startup failure now says which variable it means.
`impl/tests/test_env_config_contract.py` scans every `impl/server_*.py` for the
old shapes and feeds every knob it finds junk in a subprocess; the vocabulary and
message arithmetic are in `tts-engine-common/tests/test_settings.py`.

### 6.2 Port checklist (repeat per engine: OmniVoice, Qwen3-TTS, dots.tts)

1. Add `tts-engine-common` to the server venv.
2. `model_config = ConfigDict(extra="forbid")` on the request model.
3. Build `CAPABILITIES` with that engine's meta:
   - [ ] `engine` slug (decide stable slugs for all four — *open question Q3*)
   - [ ] `model` label, `device`, `sample_rate` (output), `watermarked`
   - [ ] `reference_audio` (required? formats? min/max duration? — OmniVoice: ~10 s recommended; Qwen3-TTS: fill in)
   - [ ] `languages` (null for English-only engines)
   - [ ] `overrides` (mark core-vocab fields `common`; set `step`/`advanced` for the rest)
4. Register the `/capabilities` route.
5. Snapshot test of the emitted doc (§8).
6. Deploy + run the §11 verification checklist.

## 7. Client App Changes

1. **On connect**: `GET /capabilities` → store as an *engine profile* keyed by `engine` slug. Refetch on reconnect and on any synthesis 422 mentioning an unknown field (cheap self-healing).
2. **`schema_version` gate**: version > supported → minimal mode (§3.5). Version ≤ supported → full render.
3. **Form rendering**: §4.3 widget rules; `group: common` fields get the polished shared widgets; `group: engine` fields render generically; `advanced: true` collapsed by default.
4. **Request path unchanged**: POST the rendered fields top-level to `profile.endpoint`.
5. **Watermark disclosure**: show a notice when `watermarked: true` (responsible-AI surface — the end user should know the audio is watermarked).
6. **Sample-rate handling**: if the app pipelines audio at a fixed rate, resample from `profile.sample_rate` (or request the server to — out of scope here).

## 8. Testing Strategy

| Layer | What | Where |
|---|---|---|
| Unit | JSON-schema → `ParamSpec` mapping table: plain int/float/str/bool, `int \| None` (`anyOf` + null), `Literal` enum, `str \| Literal \| None`, bounds, min/max length, description passthrough, default extraction | `tts-engine-common/tests/test_derive.py` |
| Unit | Unknown override key → `ValueError` at build time | same |
| Contract | Every `doc.parameters[].name` ∈ `request_model.model_fields`; overrides keys ⊆ model fields (asserted at import, re-checked in test) | `tts-engine-common/tests/test_contract.py` |
| Route | `/capabilities` → 200, `application/json`, body equals built doc, cache header present | `tts-engine-common/tests/test_route.py` |
| Server (per engine) | **Snapshot test** of the full capabilities JSON; PRs that change the doc must show the diff | each server repo |
| Server (per engine) | POST unknown field → 422 naming it (regression test for D5) | each server repo |
| E2E (GPU box) | `/health`, `/capabilities`, `/synthesize` round-trip per engine; app matrix: every engine × every advertised param at default + one non-default value | manual, §11 |

Note: `tts-engine-common` and the contract/derive tests run on any dev box (no GPU, no engine deps) — the only GPU-box-dependent step is the E2E smoke.

## 9. Milestones & Acceptance Criteria

| M | Work | Est. | Acceptance criteria |
|---|---|---|---|
| M0 | Finalize this plan; answer open questions (§10); fix engine slugs | 0.5 d | Plan approved; Q1–Q5 answered |
| M1 | `tts-engine-common` package: models, derive, route, core; full test suite green | 1 d | Unit + contract + route tests pass on a dev box without GPU |
| M2 | Chatterbox integration (reference impl, §6.1) + snapshot + 422 tests | 0.5 d | Tests green locally; on GPU box: `/capabilities` matches snapshot, `extra` field → 422, `/synthesize` unchanged behavior |
| M3 | Port OmniVoice, Qwen3-TTS, 4th engine (§6.2) | 1 d | Each: snapshot + 422 tests green; §11 checklist passed on the box |
| M4 | App: profile fetch/cache, generic renderer, version gate, watermark notice, raw-JSON escape hatch | 1–2 d | Manual matrix passes for all four engines; adding a *new* param to a server requires **zero** app code change (prove with one throwaway param) |
| M5 *(optional)* | OpenAI-compat `POST /v1/audio/speech` per engine (plain text→wav, no reference audio) | 0.5 d each | Any OpenAI-SDK client can synthesize against the fleet |

M1–M3 can proceed in parallel per engine once M1 lands; M4 only needs M2 to start (develop against Chatterbox, verify against the rest in M3).

## 10. Risks, Edge Cases & Open Questions

**Risks / edge cases**
- *R1 — `anyOf` normalizer is the only fiddly code in the shared package.* Mitigated by the exhaustive mapping-table unit tests (M1). Fallback if it ever bites: allow an explicit per-field `ParamSpec` override in the override map, bypassing derivation for that field.
- *R2 — `extra="forbid"` can break a client that already sends fields a server silently drops today.* Mitigation: before flipping it (M2), grep the app's request builders for fields not in each engine's schema. Expected clean; verify anyway.
- *R3 — Same field name, different semantics across engines* (e.g. a future `temperature` with different ranges). Per-engine metadata makes this *visible* (the app renders per-engine bounds), which is strictly better than today — but core-vocabulary names must keep stable semantics; any semantic change is a `schema_version` bump.
- *R4 — Doc grows stale relative to the model.* Structurally prevented (D4); the snapshot test is the second wall.

**Open questions (need owner decision at M0)**
- **Q1.** Core vocabulary: confirm `text` / `audio_base64` / `language` / `seed` as the agreed `group: common` set (does any engine use a different *name* for its reference-audio field today? If so, we standardize names at M2–M3 — a one-time breaking change to those servers, acceptable since the app is the only client).
  - **Answer**: the proposed set of common fields looks insufficient. Most voice cloners (not all) require a `reference_text`. I think that should be included and marked as optional
- **Q2.** Where does `tts-engine-common` live? Private git repo (recommended — installable by path/git ref from each server venv) vs. a folder inside one repo others depend on.
  - **Answer**: this repo (tts-serve) has been created to house both the tts-engine-common and all the implementations of it.
- **Q3.** Stable engine slugs: `dots.ttx`, `omnivoice`, and `qwen3-tts` implementations have all been tested and work with the app. `chatterbox` was a very recent addition and is not yet tested. (Chatterbox was in fact the motivation to finally standardize this). Is the `chatterbox` implementation salvageable?
  - **Answer**: Likely, none of the current implementations are salvageable - this work might involve a ground-up rewrite of all of them.
- **Q4.** chatterbox's actual parameter surface — need to sanity-check that every shape in §4.2 is expressible (e.g. if it has a `string`-without-enum param or a `boolean`, we're covered; if it has something weirder, the escape hatch absorbs it).
  - **Answer**: we can learn this during implementation, and adjust the current chatterbox script (or rewrite it entirely) as needed.
- **Q5.** Do we want `Cache-Control` on `/capabilities` (proposed: `max-age=300`), and does the app ever run against multiple *versions* of the same engine slug simultaneously (affects profile-cache keying — proposed key: `engine + schema_version`)?
  - **Answer**: no cache-control for now. App will interrogate `/capabilities` on each initial connection. Also: our assumption is that the application will never run against multiple versions simultaneously.

## 11. Verification Checklist (GPU server, per engine)

```bash
# 1. Discovery
curl -s localhost:7500/capabilities | jq .
#    - schema_version == 1
#    - parameters[] names match what the UI renders
#    - reference_audio.languages/etc. correct for this engine

# 2. Strictness
curl -s -X POST localhost:7500/synthesize -H 'Content-Type: application/json' \
  -d '{"text":"hi","audio_base64":"...","exaggeration":0.9}'   # on a non-chatterbox engine
#    - expect 422 naming "exaggeration"

# 3. Regression: existing synthesis path unchanged
#    - one /synthesize call per engine at all-default params, audio sanity-checked

# 4. App matrix
#    - connect to each engine → options panel shows exactly the advertised params
#    - move each slider/selector to a non-default value → request contains it → no 422
```

---

## Appendix A: What we explicitly rejected

| Option | Why not |
|---|---|
| Adopt OpenAI `/v1/audio/speech` as *the* API | 4-parameter surface; no discoverability; reference-audio/cloning doesn't map to `voice`. (Kept as optional M5 side-car.) |
| Universal superset request schema (all params, most N/A) | The LCM's failure mode inverted; N/A fields, conflicting semantics, and every engine breaking on every other's validation. |
| `extra: dict` passthrough bag in the request | Right tool for *uncontrolled third-party* clients; we own both ends, so typed fields + `extra="forbid"` + discovery doc is simpler and stricter. Revisit if that assumption changes. |
| Hand-maintained capabilities JSON per server | Drifts from the Pydantic model the moment someone edits a `Field(...)`. Derivation (D4) removes the failure class entirely. |
| App scrapes `/openapi.json` | Workable in a pinch, but OpenAPI carries FastAPI/pydantic noise and no UI-hint slots (`group`, `advanced`, `step`). The capabilities doc is a curated projection; ~40 lines of shared code earn its keep. |
