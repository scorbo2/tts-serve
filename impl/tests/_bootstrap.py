"""Shared import/environment bootstrap for the impl/ server tests.

Imported by both ``conftest.py`` (pytest) and ``update_snapshots.py``
(standalone) so the two always agree on sys.path and environment.  If they
ever diverge, the committed snapshots would no longer match what the tests
expect — so there is exactly one copy of this logic.
"""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent            # impl/tests
IMPL_DIR = HERE.parent                            # impl
REPO_ROOT = IMPL_DIR.parent                       # repo root
COMMON_SRC = REPO_ROOT / "tts-engine-common" / "src"
STUBS_DIR = HERE / "stubs"


def setup() -> None:
    # 1. Server modules + tts_engine_common on the import path.
    for path in (str(IMPL_DIR), str(COMMON_SRC)):
        if path not in sys.path:
            sys.path.insert(0, path)

    # 2. Stubs LAST, so real installed packages (site-packages) always win;
    #    the stubs only fill in what is missing on this machine (torch,
    #    numpy, soundfile, loguru, and the engine packages on a dev box).
    if str(STUBS_DIR) not in sys.path:
        sys.path.append(str(STUBS_DIR))

    # 3. Pin the environment to the servers' documented defaults so the
    #    /capabilities snapshots are deterministic regardless of the ambient
    #    environment.  The servers read config at import time, so this must
    #    run before any server module is imported.
    os.environ["CHATTERBOX_DEVICE"] = "cuda"
    os.environ.pop("CHATTERBOX_T3_MODEL", None)  # default: v3
    os.environ["OMNIVOICE_DEVICE"] = "cuda"
    os.environ.pop("OMNIVOICE_MODEL", None)      # default: k2-fsa/OmniVoice
    os.environ["QWEN3TTS_DEVICE"] = "cuda"
    os.environ.pop("QWEN3TTS_MODEL", None)       # default: Qwen/Qwen3-TTS-12Hz-1.7B-Base
    os.environ.pop("QWEN3TTS_MLX_MODEL", None)   # default: mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit
    os.environ["FASTER_QWEN3TTS_DEVICE"] = "cuda"
    os.environ.pop("FASTER_QWEN3TTS_MODEL", None)  # default: Qwen/Qwen3-TTS-12Hz-1.7B-Base
    os.environ.pop("DOTS_TTS_MODEL", None)       # default: rednote-hilab/dots.tts-soar
    os.environ.pop("INDEXTTS_MODEL_DIR", None)   # default: checkpoints
    os.environ.pop("INDEXTTS_DEVICE", None)      # default: auto-select (stub torch -> 'cpu')
    os.environ.pop("INDEXTTS_USE_BF16", None)
    os.environ.pop("INDEXTTS_USE_QWEN_EMO", None)
    os.environ["LUX_TTS_DEVICE"] = "cuda"
    os.environ.pop("LUX_TTS_MODEL", None)        # default: YatharthS/LuxTTS
    os.environ.pop("LUX_TTS_THREADS", None)      # default: 4
    os.environ.pop("LUX_TTS_PROMPT_CACHE_SIZE", None)  # default: 8
    os.environ.pop("LUX_TTS_CLIPPED_RETRIES", None)  # default: 2
    os.environ["VOXCPM_DEVICE"] = "cuda"          # mirror server's documented default
    os.environ.pop("VOXCPM_MODEL", None)         # default: openbmb/VoxCPM2
    # no VOXCPM_MPS_DTYPE needed (default float32 is fine for deterministic snapshots)
    os.environ["BREEZEBLUE_DEVICE"] = "cuda"
    os.environ.pop("BREEZEBLUE_MODEL", None)     # default: BreezeBlue/breeze-tts-2
    os.environ.pop("BREEZEBLUE_FAST_ALL", None)  # default: 0 (eager)
    os.environ["MING3_TTS_DEVICE"] = "cuda"      # mirror server's documented default
    os.environ.pop("MING3_TTS_MODEL", None)      # default: inclusionAI/Ming-3.0-tts-0.5b
    os.environ.pop("MING3_TTS_TEXT_NORMALIZATION", None)  # default: 1 (documented in the server docstring)
    os.environ["MING3_TTS_MOE_DEVICE"] = "cuda"  # mirror server's documented default
    os.environ.pop("MING3_TTS_MOE_MODEL", None)  # default: inclusionAI/Ming-3.0-tts-tiny
    os.environ.pop("POCKET_TTS_MODEL", None)     # default: english
    os.environ.pop("POCKET_TTS_CONFIG", None)    # default: unset (language model, not custom config)
    os.environ.pop("POCKET_TTS_QUANTIZE", None)  # default: 0
    os.environ["AUDIO8_TTS_DEVICE"] = "cuda"      # mirror server's documented default
    os.environ.pop("AUDIO8_TTS_MODEL", None)      # default: Edge0/Audio8-TTS-Realistic-Air
    os.environ.pop("AUDIO8_TTS_DTYPE", None)      # default: auto (bf16 on CUDA, f32 on CPU)
    os.environ["KITTENTTS_DEVICE"] = "auto"      # mirror server's documented default (capabilities 'device' is machine-dependent; the snapshot test pops it)
    os.environ.pop("KITTENTTS_MODEL", None)      # default: KittenML/kitten-tts-2
    os.environ.pop("KITTENTTS_DECODER", None)    # default: empty (repository default decoder)
    os.environ.pop("KITTENTTS_WEIGHTS", None)    # default: empty (repository default weights)
    os.environ["VELVET_VOICE_DEVICE"] = "cuda"     # mirror server's documented default
    os.environ.pop("VELVET_VOICE_BUNDLE", None)    # default: small (18M)
    os.environ.pop("VELVET_VOICE_CODEC", None)     # default: 48k
    os.environ.pop("VELVET_VOICE_FLOW_GAIN", None) # default: 1.1
    os.environ.pop("VELVET_VOICE_CACHE_DIR", None) # default: velvet_models

    # Every server parses its <PREFIX>_PORT at import time now (issue #100), so a
    # junk port left over in somebody's shell would abort the suite at import
    # instead of being ignored.  Ports are never part of /capabilities, so the
    # value does not matter here -- only that it is the server's own default.
    for port_var in (
        "AUDIO8_TTS_PORT",
        "BREEZEBLUE_PORT",
        "CHATTERBOX_PORT",
        "DOTS_TTS_PORT",
        "FASTER_QWEN3TTS_PORT",
        "INDEXTTS_PORT",
        "KITTENTTS_PORT",
        "LUX_TTS_PORT",
        "MING3_TTS_MOE_PORT",
        "MING3_TTS_PORT",
        "OMNIVOICE_PORT",
        "POCKET_TTS_PORT",
        "QWEN3TTS_MLX_PORT",
        "QWEN3TTS_PORT",
        "VELVET_VOICE_PORT",
        "VOXCPM_PORT",
    ):
        os.environ.pop(port_var, None)
