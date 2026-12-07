# tts-serve

A wrapper framework that turns local, open-source TTS engines into **one
consistent REST API** with machine-discoverable configuration.

## Why?

There are a large (and growing) number of open-source TTS engines that can be
cloned and run locally. Some ship a demo web app, some a REST API — but each
engine exposes a different set of parameters, or similar parameters under
different names. An application that wants to support several engines is
stuck either offering a lowest-common-denominator experience or building a
separate UI per engine.

tts-serve inverts that. Every engine is wrapped by a small FastAPI server
that speaks one **common language** (a "core" request/response vocabulary)
and exposes everything engine-specific through a machine-readable
`GET /capabilities` endpoint. A client application only ever needs to support
tts-serve — which engine is on the other end becomes a server-side detail,
and the client can build its UI dynamically from `/capabilities`.

## Engines

Here are the TTS engines supported so far.
Suggest a new one on the [project issues page](https://github.com/scorbo2/tts-serve/issues)!

- [Chatterbox](impl/server_chatterbox.md)
- [OmniVoice](impl/server_omnivoice.md)
- [Qwen3-TTS](impl/server_qwen3TTS.md)
- [Qwen3-TTS (MLX)](impl/server_qwen3TTS_mlx.md)
- [Faster Qwen3-TTS](impl/server_fasterQwen3TTS.md)
- [dots.tts](impl/server_dotsTTS.md)
- [Index-TTS](impl/server_indexTTS.md)
- [LuxTTS](impl/server_luxTTS.md)
- [VoxCPM](impl/server_voxcpm.md)
- [Breeze TTS 2](impl/server_breezeBlue.md)
- [Pocket TTS](impl/server_pocketTTS.md)
- [Ming 3 TTS (0.5b)](impl/server_ming3TTS.md)
- [Ming 3 TTS (MoE)](impl/server_ming3TTS_moe.md)
- [Audio8 TTS (Realistic Air)](impl/server_audio8TTS.md)
- [KittenTTS 2](impl/server_kittenTTS.md)
- [VelvetVoice](impl/server_velvetVoice.md)

## Quickstart

Refer to the `Installation` section in one of the engine-specific documents above.

Note: you can install multiple engines on the same server, provided they
each have their own environment (venv, conda). Do not install multiple engines
in the same environment - their dependency trees will conflict. With `uv`, some
engines can also get a dedicated environment built from a local git checkout
of the engine, and started with `python3 tools/serve.py <engine>` (see `envs/`
and the engine's document).

Once up and running, you can use the supplied `speak.py` tool to talk to it:

```bash
# What parameters does this server accept?
python tools/speak.py --server http://localhost:7500 --list-server-params

# Synthesize from reference audio + transcript:
python tools/speak.py --server http://localhost:7500 \
  --ref-audio /path/to/reference.wav \
  --ref-audio-transcript /path/to/transcript.txt
```

You can also use `curl` to quickly verify server health:

```
curl http://localhost:7500/health
```

Every server has:
- `GET /` - informational landing page
- `GET /health` - server health (type, model, device, and the tts-serve release `version`)
- `GET /docs` - Swagger docs
- `POST /synthesize` - synthesize speech

Configuration is via environment variables. Refer to the
engine-specific docs linked above for details.

## The common API

Core request fields (supported by every engine, some optional):

| Field | Meaning |
|---|---|
| `text` | Text to synthesize |
| `audio_base64` | Reference voice sample, base64 (WAV/MP3/OGG/FLAC — anything soundfile decodes) |
| `reference_text` | Transcript of the reference sample (optional where the engine can work without it) |
| `language` | Language hint; form differs per engine (code vs name vs free-form — see `/capabilities`) |
| `seed` | Random seed for reproducibility (echoed in the response) |

Core response fields:

| Field | Meaning |
|---|---|
| `audio_base64` | Generated audio, base64 WAV (PCM 16-bit) |
| `sample_rate` | Output sample rate in Hz |
| `seed` | The seed actually used |
| `time_used` | Wall-clock seconds for synthesis |
| `rtf` | Real-time factor (`time_used` / audio duration), or `null` if not computable |
| `fid` | Per-request id (engine extras follow, e.g. `num_steps`) |

**Tracking one request.** That `fid` is minted the moment your request arrives,
so it is on every line the server logs about it and on the end of any error it
causes:

```
2026-11-28 14:02:11 | INFO | server_qwen3TTS:synthesize - [9f3c1a…f0] Synthesizing: seed=42, text_len=44, …
2026-11-28 14:02:19 | INFO | server_qwen3TTS:synthesize - [9f3c1a…f0] Synthesis complete: 8.4 s wall-clock, 6.1 s audio, RTF=1.372
```

With four clients hammering one server, `grep "9f3c1a" server.log` (or the full
id from the response) gives you exactly one request's block — and a 500 answers
with `detail: "… [fid 9f3c1a…]"`, so the report you file points at the
traceback you cannot see. 422s carry no id: a rejected body never reaches the
handler that mints one.

Everything else an engine supports is advertised in `GET /capabilities` with
type, default, bounds, enum, and step info — see
[`docs/01-server-generification.md`](docs/01-server-generification.md) for the
full design, and [`tts-engine-common/README.md`](tts-engine-common/README.md)
for how the endpoint is generated.

## Repository layout

```
tts-engine-common/   Shared FastAPI/Pydantic package (no torch): capabilities
                     derivation, core models, /capabilities route, audio staging
                     and the one output WAV encoder, helpers.
impl/                The engine servers + their (GPU-free) tests.
envs/                Optional per-engine uv environments (local engine checkouts).
tools/               speak.py command-line testing tool; serve.py envs/ launcher.
docs/                Design documents.
```

## Development

```bash
# Full test suite (works on a dev box with no torch/GPU — see impl/README.md)
python -m pytest tts-engine-common/tests/ impl/tests/ tools/tests/

# Regenerate the /capabilities snapshots after changing a request schema
python impl/tests/update_snapshots.py
```

### Versioning

tts-serve keeps two independent version numbers — don't conflate them:

- **Release version** (`RELEASE_VERSION` in `tts-engine-common/src/tts_engine_common/core.py`):
  the number every server reports as `version` from `GET /health`. When you start a
  release cycle, bump this constant **in the same commit** where you add the
  README changelog placeholder below; the final value must match the release's
  git tag (tags have no `v` prefix: `1.4`, not `v1.4`).
- **Schema version** (`SCHEMA_VERSION`, same file): the client-contract version,
  advertised as `schema_version` in `GET /capabilities`. Bump it **only** for
  backwards-incompatible changes to the request/response contract — new engines
  and new optional parameters are additive and must not bump it, because
  version-gating clients (like `tools/speak.py`) refuse unknown schema versions
  outright.

If a release cycle breaks backwards compatibility, both numbers move: the
release version per the usual cycle, and `SCHEMA_VERSION` once, with the
capabilities snapshots regenerated.

## Testing

In addition to a full suite of unit tests, manual testing is possible via
REST calls using `curl` or some Postman-like tool against a running `tts-serve` instance:

```
curl http://localhost:7500/health # shows basic server information including server type
curl http://localhost:7500/capabilities # full capabilities list in Json format
```

Actual speech generation is better handled via the `speak.py` script,
available in the `tools` directory:

```
python3 speak.py -h # show general help
python3 speak.py --server http://localhost:7500 --list-server-params # inspect capabilities
```

## Documentation

This project is built with spec-driven development. The human comes up with a detailed spec,
and the LLM (Qwen 3.8 27B mostly) does the actual implementation. The specs should be kept
up to date with code changes, either by amending the spec doc in question, or superseding or
supplementing it with a newer/supplemental one. This avoids code/spec drift over time.

- [`docs/00-project-overview.md`](docs/00-project-overview.md) — project goals and the common vocabulary
- [`docs/01-server-generification.md`](docs/01-server-generification.md) — `/capabilities` design and open questions
- [`docs/02-language-handling.md`](docs/02-language-handling.md) — Amendments to `language` parameter handling
- [`docs/03-speak-script.md`](docs/03-speak-script.md) — addition of a handy command-line testing tool
- [`docs/04-engine-environments.md`](docs/04-engine-environments.md) — per-engine uv environments built from local engine checkouts

## Release notes

- **2026-09-10** [v1.0]
  - initial release
  - 6 supported engines: Chatterbox, Omnivoice, Qwen3-TTS, faster-Qwen3-TTS, dots.tts, IndexTTS
- **2026-09-15** [v1.1]
  - Added support for LuxTTS
- **2026-09-18** [v1.2]
  - Added support for Qwen3-TTS (MLX)
- **2026-09-22** [v1.3]
  - Added support for VoxCPM (#22)
  - Expose `xvec_only` as a faster-qwen3-TTS option (#37)
  - Fix Chatterbox install instructions (#43)
  - Fix Qwen3-TTS MLX emoji-handling bug (#35)
  - Update new-tts-engine skill a little (#42)
- **2026-09-27** [v1.4]
  - Added support for BreezeBlue (#20)
- **2026-11-30** (v1.5)
  - Added support for Ming 3 TTS: 0.5b dense and 7.9B MoE ("tiny") voice
    cloning, two servers (the engine's two checkpoints pin conflicting
    dependencies)
  - Fix bug in LuxTTS where unspeakable text (`...`, `1234`,
    markdown fragments, emoji, Cyrillic/Japanese/Korean or anything without
    an ASCII letter or a Chinese character) would throw a 500 server error.
    It's now a 422 with an actionable message. (#70)
  - Added support for Audio8 TTS (Realistic Air): 44.1 kHz zero-shot cloning
    with the reference clip's exact transcript, 23 languages detected from
    the text, and a response `finished` flag that admits when the model ran
    out of its context budget. (#68)
  - Added support for KittenTTS 2: 1-bit 1.7B speech LM with 115 built-in
    voices and zero-shot cloning; 24 kHz; also runnable from a local engine
    checkout via `envs/kittentts/` (#60)
  - Fix: KittenTTS advertised a 5-30 s reference-clip window but only
    enforced the floor; an over-long clip is now a 400 (before it is staged
    to disk) and `/capabilities` reports `max_duration_s`. (#81)
  - Cleanup: device selection follows shared contract across every server (#73)
  - Fix: 422 no longer echoes huge payload back to client. (#78)
  - Added support for Pocket TTS: CPU-only, 24 kHz, zero-shot cloning or one
    of the checkpoint's preset voices; per-process language via
    `POCKET_TTS_MODEL` (#56)
  - Minor code cleanup for PocketTTS (#79)
  - Fix: the WAV output encoder is shared by every server now. (#80)
  - Generate fid at the start of each request, not at the end. (#82)
  - Fix: the comment explaining the `audio_base64` size cap lied in ten of the
    fifteen servers (eight promised "~5 min of 24 kHz audio" where 10M base64
    characters hold ~156 s; IndexTTS promised "~7 min" for 170 s). The cap is
    one shared constant every server borrows now, and a contract test does the
    division for every server's sentence. (#84)
  - Trim down `AGENTS.md` by a lot (it read like a Russian novel) (#83)
  - Add GitHub links to all server doc pages (#69)
  - Add workaround note for known Ming3-TTS issue on Blackwell cards (#93)
- **Work in progress; add release date when ready** (v1.6)
  - Added support for VelvetVoice: one-step flow-matching TTS descended from
    Pocket TTS, 48 kHz (or 24 kHz), and the fastest engine here so far
    (RTF ~0.03-0.05 on a 4070, usable on CPU). Three mutually exclusive voice
    sources: zero-shot cloning from a reference clip (**WAV only**), a
    *described* voice (`voice_description` plus the engine's
    `emotion`/`gender`/`speed`/`pitch` controls), or one of the bundle's 27
    preset voices; `normalize_text` opts into the engine's neural text
    normalizer, and `VELVET_VOICE_LOAD_MODE` picks what a process loads.
    Runnable from a local engine checkout via `envs/velvetvoice/` (#97)
  - Added `impl/tests/test_enum_contract.py`: no two servers may advertise the
    same enum member set in different orders (pydantic's core-schema cache
    conflates them, so `/capabilities` would depend on import order — found
    while adding VelvetVoice, whose voice list matched Pocket TTS's)
