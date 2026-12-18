# tts-engine-common

Shared building blocks for [tts-serve](../README.md) TTS engine servers:
capabilities derivation, the core request/response vocabulary, the
`GET /capabilities` route, and small helpers.

Deliberately pure **FastAPI + Pydantic** — no torch, no engine libraries — so
it installs light, imports with no side effects, and tests on any dev box.

## Why capabilities are *derived*, not written

The classic failure mode of a discovery endpoint is drift: the documentation
says one thing, the validator does another. Here the `/capabilities` document
is **projected from the exact Pydantic model that validates
`POST /synthesize`** (design decision D4 in
[`docs/01-server-generification.md`](../docs/01-server-generification.md)).
There is one source of truth, so the two cannot drift.

What the JSON schema cannot express (UI sugar like `step` and `advanced`, and
static per-server facts like `watermarked`) is layered on via a small,
validated override map. Overrides that would *lie* about validation (changing
a field's `name` or `type`) are rejected at import time.

## API

| Symbol | Purpose |
|---|---|
| `build_capabilities(request_model, *, engine, model, device, sample_rate, watermarked, endpoint=..., reference_audio=..., languages=..., overrides=...) -> Capabilities` | Project a Pydantic request model into the capabilities document. Raises `ValueError` for bad overrides, `DerivationError` for unsupported schema shapes. |
| `capabilities_endpoint(doc) -> handler` | Async FastAPI handler serving the document as JSON (serialized once at build time). |
| `add_capabilities_route(app, doc, path="/capabilities")` | Convenience: mount the endpoint on an existing app. |
| `CoreSynthesisResponse` | Base response model: `audio_base64`, `sample_rate`, `seed`, `time_used`, `rtf`. Subclass it to add engine extras. Sanitizes engine `inf`/`nan` (`rtf` → `null`, `time_used` → `0.0`) because JSON cannot represent them. |
| `Capabilities` / `ParamSpec` / `ReferenceAudioSpec` | The document models (all `extra="forbid"`). |
| `decode_base64(data) -> bytes` | Strict base64 decode (`validate=True`); `ValueError` on malformed input. |
| `compute_rtf(time_used_s, num_samples, sample_rate) -> float \| None` | Real-time factor; `None` when the duration is zero or the result non-finite. |
| `new_request_id() -> str` | The per-request correlation id (`fid`) every server mints on the first line of `synthesize()`. **Do not mint one in the response** (see [Request identity](#request-identity-one-fid-per-request)). |
| `numpy_to_wav_bytes(audio_array, sample_rate) -> bytes` | The output encoder every server calls: sanitise, then 16-bit PCM WAV. **Do not write a WAV in a server** (see [Audio output](#audio-output-one-encoder-for-fifteen-servers)). |
| `sanitize_audio_samples(samples) -> ndarray` | The arithmetic above the encoder: NaN → silence, ±inf → ±`FULL_SCALE`, then clamp to ±1.0. |
| `temp_audio_dir(name) -> Path` | Per-server staging directory under the system temp dir (created). Respects `$TMPDIR`. |
| `stage_audio(raw_bytes, directory) -> str` | Content-addressed (SHA-256) staging, written atomically, file **kept**. For engines that cache conditioning per path (repeat requests with the same clip reuse the file). |
| `write_temp_audio(raw_bytes, directory) -> str` / `cleanup_temp(path)` | One-shot UUID-named staging + best-effort removal. For engines that read the prompt once and do not cache by path. |
| `CORE_FIELDS` | The common vocabulary: `{"text", "audio_base64", "reference_text", "language", "seed"}`. Fields in this set are tagged `group: "common"` in the document. |
| `SCHEMA_VERSION` | Currently `2`; bump only on breaking document changes. |
| `add_validation_error_handler(app)` | Replace FastAPI's default 422 handler with the shared **redacting** one. Every tts-serve server calls this exactly once (see [Error responses](#error-responses-never-echo-the-payload)). |
| `redact_value(value, *, field="", limit=200)` | The rule behind it, exposed: one submitted value → a small, JSON-safe summary (bulk audio fields become `<N chars omitted>`, other long strings become a `… (N chars)` preview). |
| `redact_validation_errors(errors)` / `validation_error_response(exc)` | The error-list and `JSONResponse` layers of the same policy, for tests and for hand-rolled apps. |

### Minimal usage

```python
from pydantic import BaseModel, ConfigDict, Field
from tts_engine_common import (
    CoreSynthesisResponse, build_capabilities, capabilities_endpoint,
)

class SynthesisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(..., min_length=1, description="Text to synthesize.")
    audio_base64: str = Field(..., min_length=1, description="Reference sample, base64.")
    seed: int | None = Field(None, ge=1, le=1000)
    temperature: float = Field(0.8, ge=0.0, le=2.0)

class SynthesisResponse(CoreSynthesisResponse):
    fid: str

doc = build_capabilities(
    SynthesisRequest,
    engine="example",
    model="example/v1",
    device="cuda",
    sample_rate=24000,
    watermarked=False,
    reference_audio={
        "required": True,
        "formats": ["wav", "mp3"],
        "min_duration_s": 2.0,
        "note": "3-10 s recommended.",
    },
    overrides={"temperature": {"step": 0.05, "advanced": True}},
)

app = FastAPI()
app.add_api_route("/capabilities", capabilities_endpoint(doc), methods=["GET"])
```

`/capabilities` now describes `text`/`audio_base64` as required
(`group: "common"`), `seed`/`temperature` as optional with their bounds, and
`temperature` with `step: 0.05, advanced: true`.

## Error responses: never echo the payload

Pydantic v2 puts the *submitted input* in every validation error, and when the
error is not attached to one small scalar field the input is the **whole request
body**:

| Error | `loc` | `input` |
|---|---|---|
| `missing` (a required field omitted) | `["body", "text"]` | the entire body |
| model / cross-field validator | `["body"]` | the entire body |
| `extra_forbidden` (a typo'd field) | `["body", "typo"]` | the typo's value |
| field bound (`string_too_long`, …) | `["body", "audio_base64"]` | that field's value |

On a voice-cloning server the body carries a multi-megabyte base64 recording, so
FastAPI's default handler answered a typo with a copy of the user's reference
clip — 9,066,706 bytes in, 9,066,923 bytes out (issue #78) — and dropped that
clip into every error tracker, debug proxy and log shipper in between.

Every server therefore registers the shared handler next to its app:

```python
from tts_engine_common import add_validation_error_handler

app = FastAPI(title="...", version=RELEASE_VERSION, lifespan=lifespan)
app.add_api_route("/capabilities", capabilities_endpoint(CAPABILITIES), methods=["GET"])

# FastAPI's default 422 echoes the rejected body back -- on a voice-cloning
# server that body is someone's reference recording (issue #78).
add_validation_error_handler(app)
```

What a redacted 422 looks like (same shape clients already parse — `loc`, `msg`,
`type` and the bound in `ctx` are untouched):

```jsonc
{
  "detail": [
    {
      "type": "missing",
      "loc": ["body", "text"],
      "msg": "Field required",
      "input": {                       // the whole body, walked and redacted
        "audio_base64": "<3840060 chars omitted>",
        "reference_text": "A short, exact transcript of the reference clip."
      }
    }
  ]
}
```

The rules, in order:

- a field named `audio_base64` or `*_audio_base64` (`emotion_audio_base64`) is
  **counted, never echoed** — at any length, wherever it appears in the input;
- any other string longer than `INPUT_PREVIEW_LIMIT` (200) keeps a head preview
  and reports its true length;
- dicts and lists are walked (to a bounded depth), so a clip *inside* a body
  echo is caught by the same rule — this is the case a field-name-only check
  misses, and the one that produced the 9 MB response;
- `inf`/`nan` become `"inf"`/`"nan"`: Starlette serializes with
  `allow_nan=False`, and an unserializable input used to turn the client's 422
  into a server 500;
- at most 100 errors are listed (one per unknown key would otherwise scale with
  whatever the client POSTed), with a trailing `too_many_errors` note saying how
  many were dropped.

Nothing else is hidden. A 422 that names nothing is how a client ends up guessing
at the schema instead of reading `/capabilities`.

## Audio output: one encoder for fifteen servers

Every server ends `/synthesize` the same way, and for a long time every server
did it with its own copy-pasted helper:

```python
sf.write(buffer, np.clip(audio_array, -1.0, 1.0), sample_rate,
         format="WAV", subtype="PCM_16")
```

Twelve copies were byte-identical, one did not clamp at all, and exactly one had
been measured. The measurement is the problem: **a clip is not a sanitise.**

```python
np.clip(np.array([float("nan"), float("inf"), 1.5]), -1.0, 1.0)
# array([nan, inf, 1.0])      <- the NaN and the infinity sailed straight through
```

libsndfile then writes non-finite floats at digital full scale — measured on a
GPU box: `nan → -32768`, `+inf → +32767`. So one NaN from a codec shipped to the
client as a pair of maximum-volume clicks, and the `np.clip` in the encoder
looked exactly like a guard while doing nothing.

The shared encoder does the two steps in the order that works:

```python
from tts_engine_common import numpy_to_wav_bytes

audio_bytes = numpy_to_wav_bytes(audio_array, sample_rate)   # NaN -> silence,
audio_b64 = base64.b64encode(audio_bytes).decode("ascii")    # ±inf -> ±1, clamp
```

A server keeps only the part that needs its engine's libraries — the hop from
whatever the model returned to a 1-D float numpy array:

```python
# dots.tts: the runtime hands back a CUDA tensor, and torch stays out of this package
def _tensor_to_wav_bytes(audio_tensor: torch.Tensor, sample_rate: int) -> bytes:
    return numpy_to_wav_bytes(audio_tensor.float().cpu().squeeze().numpy(), sample_rate)
```

**Gotchas**

- The order matters. `np.nan_to_num` runs *before* `np.clip`; swapping them
  reintroduces the bug (the tests in `tests/test_audio.py` pin it by reading the
  NaN sample back out of the encoded WAV).
- Infinity becomes full scale, not silence — that is Audio8's original, measured
  behaviour, kept deliberately. NaN becomes silence, because the loudest sample
  in a response should never be a bug.
- Importing this package never needs NumPy or soundfile: `audio.py` imports both
  *inside* its function bodies, so a CPU-only dev box can `import
  tts_engine_common` without them (the optional `audio` extra in
  `pyproject.toml` lists them honestly). A server that answers a synthesis
  request needs both — which it already installed for the engine anyway.
- Multi-channel input is passed through to libsndfile as-is (interleaved or
  `(frames, channels)`); the sanitise is element-wise, so it is channel-safe.

## Request identity: one `fid` per request

Servers are sync handlers, so FastAPI runs them on a threadpool and concurrent
requests interleave. Until issue #82 every server minted its `fid` in the
`SynthesisResponse(...)` call at the very end — which meant the log lines above
it had no id at all, and a 500's traceback could not be pointed at by the client
holding the error.

Mint the id first, then use it three ways:

```python
from tts_engine_common import new_request_id

def synthesize(req: SynthesisRequest) -> SynthesisResponse:
    fid = new_request_id()                     # 1. before anything can log

    logger.info("[{}] Synthesizing: seed={}, text_len={}", fid, seed, len(req.text))
    try:
        ...
        logger.info("[{}] Synthesis complete: {:.1f} s wall-clock", fid, time_used)
        return SynthesisResponse(..., fid=fid, ...)   # 2. the client's copy
    except Exception as exc:
        logger.error("[{}] Synthesis failed: {}", fid, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"{exc} [fid {fid}]")  # 3.
```

`grep "$(fid from the response)" server.log` then returns exactly one request's
block, on every engine, in one format.

**Gotchas**

- The prefix is `"[{}] "` at the *front* of the message, with `fid` as the first
  positional argument. loguru formats positionally, so adding the placeholder
  without the argument (or vice versa) raises inside the handler — on the error
  path, which is the worst place to discover it.
- A request-scoped helper that logs outside `synthesize()` must take `fid` as a
  parameter. Its warning is otherwise the one line in the log that identifies
  nothing (LuxTTS's two pre-flight guards are the model for this).
- `_get_runtime()` is not request-scoped: its lines describe a checkpoint being
  placed on a device, and the first request to trigger the load does not own
  them. The contract test excludes it for exactly that reason.
- 422 responses carry no `fid`: a rejected body never reaches the handler that
  mints one. The app-wide `Exception` handler cannot name one either — the id is
  out of scope there — which is why every 500 raised *inside* `synthesize()`
  names it in its own `detail`.
- An engine that has its own request id (dots.tts returns one; Breeze TTS 2
  accepts a `request_id`) gets *ours*. An id that arrives with the result is
  too late to have labelled the request that caused it.

## The capabilities document

```jsonc
{
  "schema_version": 2,
  "engine": "chatterbox",                  // stable slug
  "model": "chatterbox-multilingual-v3",   // checkpoint in use
  "device": "cuda",
  "sample_rate": 24000,
  "watermarked": true,
  "endpoint": "/synthesize",
  "reference_audio": {                     // null if the engine does not clone
    "required": true,
    "formats": ["wav", "mp3", "ogg", "flac"],
    "min_duration_s": 2.0,
    "max_duration_s": null,                // omitted when null
    "note": "Only the first 10 s are used for speaker conditioning."
  },
  "languages": ["ar", "da", "..."],        // null when free-form / agnostic
  "parameters": [
    {
      "name": "text",
      "type": "string",                    // string | integer | number | boolean | array
      "required": true,                    // no default in the model => required
      "default": null,
      "description": "Text to synthesize.",
      "min": null, "max": null, "step": null,
      "min_exclusive": false, "max_exclusive": false,   // gt=/lt= vs ge=/le=
      "enum": null,
      "min_length": 1, "max_length": null,
      "item_type": null, "min_items": null, "max_items": null,
      "item_labels": null,
      "group": "common",                   // "common" | "engine"
      "advanced": false
    }
    // For "type": "array", the item fields describe the elements, e.g.:
    // { "name": "emotion_vector", "type": "array", "item_type": "number",
    //   "min_items": 8, "max_items": 8,
    //   "item_labels": ["happy", "angry", "sad", "afraid", "disgusted",
    //                   "melancholic", "surprised", "calm"], ... }
    // ...
  ]
}
```

Notes:

- `type` values mirror the JSON Schema types, so a client can drive input
  rendering (select / spinner / checkbox / text) straight from the document.
- `enum` values are always strings (numeric literals are coerced for
  rendering).
- `min`/`max` are always numeric or null, and `min_exclusive`/`max_exclusive`
  say whether the bound **excludes** its own value (a Pydantic `gt=`/`lt=`, as
  opposed to `ge=`/`le=`). When either flag is true, do not offer the bound
  itself as a selectable value — the server rejects it with a `422`.
- `languages: null` means "the engine accepts free-form language input" —
  do not treat it as "no languages supported".
- `item_type`/`min_items`/`max_items` are only meaningful for `"array"`
  parameters (null otherwise). Array items are always flat scalars —
  nested arrays and object items are rejected at import time.
- `item_labels` (per-item display labels) is only valid for **fixed-size**
  arrays: `min_items == max_items` with one non-empty label per item, or the
  `ParamSpec` construction fails at import. It is carried via the
  per-server override map (`build_capabilities(..., overrides={...})`),
  since the JSON schema cannot express display labels.

## Known limitations

- Supported field types: `string`, `integer`, `number`, `boolean` and `array`
  (including `X | None` unions and `Literal` enums). Arrays must have flat
  scalar items (`item_type` ∈ string/integer/number/boolean) plus optional
  `min_items`/`max_items` (and optional `item_labels` for fixed-size
  arrays, via overrides). Any other JSON Schema shape (nested arrays,
  objects as items, ambiguous unions) raises `DerivationError` at import
  time rather than emitting a document that misdescribes validation.
- `step` is a UI hint, not validation — the model's own bounds are enforced.
- The document is static for the server's lifetime (it describes the request
  schema, which is fixed at import time). No `Cache-Control` header is sent:
  clients re-interrogate on every connection and must see changes immediately.
- 422 bodies are redacted (see
  [Error responses](#error-responses-never-echo-the-payload)): never match an
  error's `input` against your own request to tell the difference between two
  rejected payloads — compare `loc` and `type`.

## Testing

```bash
python -m pytest tests/
```

The suite covers the schema-derivation mapping table (bounds, enums, unions,
required-ness, overrides, error paths), the response sanitizers, and the 422
redaction rules (`test_errors.py`). The engine servers' own tests (in
`impl/tests/`) snapshot the live `/capabilities` output end-to-end, and
`impl/tests/test_error_contract.py` asserts every server actually registered the
shared handler and never echoes a clip back.
