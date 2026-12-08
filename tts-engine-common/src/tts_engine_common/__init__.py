"""tts-engine-common: shared building blocks for tts-serve TTS engine servers.

Deliberately pure fastapi + pydantic — no torch, no engine libraries — so it
installs light, imports with no side effects, and tests on any dev box.

``audio`` is the one module that touches NumPy and soundfile, and it imports
them inside its function bodies: importing this package never needs them, only
answering a synthesis request does.
"""

from .audio import FULL_SCALE, numpy_to_wav_bytes, sanitize_audio_samples
from .core import (
    CORE_FIELDS,
    MAX_AUDIO_B64_CHARS,
    RELEASE_VERSION,
    SCHEMA_VERSION,
    compute_rtf,
    decode_base64,
    new_request_id,
    pcm_seconds_for_b64_chars,
)
from .derive import DerivationError, build_capabilities, spec_from_schema
from .devices import (
    DEFAULT_DEVICE_FAMILIES,
    DeviceSpec,
    cuda_ordinal_error,
    parse_device,
    require_cuda_available,
)
from .errors import (
    INPUT_PREVIEW_LIMIT,
    add_validation_error_handler,
    is_bulk_field,
    redact_validation_error,
    redact_validation_errors,
    redact_value,
    validation_error_response,
)
from .language import (
    DEFAULT_LANGUAGE,
    canonical_language_codes,
    canonical_language_literal,
    is_language_code,
    normalize_language,
    validate_language_code,
)
from .models import (
    Capabilities,
    CoreHealthResponse,
    CoreSynthesisResponse,
    ParamSpec,
    ReferenceAudioSpec,
)
from .route import add_capabilities_route, capabilities_endpoint
from .settings import (
    BOOL_SPELLINGS,
    FALSE_SPELLINGS,
    TRUE_SPELLINGS,
    parse_bool_setting,
    parse_float_setting,
    parse_int_setting,
)
from .staging import (
    cleanup_temp,
    stage_audio,
    temp_audio_dir,
    write_temp_audio,
)

__version__ = "0.1.0"

__all__ = [
    "BOOL_SPELLINGS",
    "CORE_FIELDS",
    "DEFAULT_DEVICE_FAMILIES",
    "DEFAULT_LANGUAGE",
    "FALSE_SPELLINGS",
    "FULL_SCALE",
    "INPUT_PREVIEW_LIMIT",
    "MAX_AUDIO_B64_CHARS",
    "RELEASE_VERSION",
    "SCHEMA_VERSION",
    "TRUE_SPELLINGS",
    "Capabilities",
    "CoreHealthResponse",
    "CoreSynthesisResponse",
    "DerivationError",
    "DeviceSpec",
    "ParamSpec",
    "ReferenceAudioSpec",
    "__version__",
    "add_capabilities_route",
    "add_validation_error_handler",
    "build_capabilities",
    "capabilities_endpoint",
    "canonical_language_codes",
    "canonical_language_literal",
    "cleanup_temp",
    "compute_rtf",
    "cuda_ordinal_error",
    "decode_base64",
    "is_bulk_field",
    "is_language_code",
    "new_request_id",
    "normalize_language",
    "numpy_to_wav_bytes",
    "parse_bool_setting",
    "parse_device",
    "parse_float_setting",
    "parse_int_setting",
    "pcm_seconds_for_b64_chars",
    "redact_validation_error",
    "redact_validation_errors",
    "redact_value",
    "require_cuda_available",
    "sanitize_audio_samples",
    "spec_from_schema",
    "stage_audio",
    "temp_audio_dir",
    "validate_language_code",
    "validation_error_response",
    "write_temp_audio",
]
