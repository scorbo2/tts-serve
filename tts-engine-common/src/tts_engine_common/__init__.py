"""tts-engine-common: shared building blocks for tts-serve TTS engine servers.

Deliberately pure fastapi + pydantic — no torch, no engine libraries — so it
installs light, imports with no side effects, and tests on any dev box.
"""

from .core import (
    CORE_FIELDS,
    RELEASE_VERSION,
    SCHEMA_VERSION,
    compute_rtf,
    decode_base64,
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
from .staging import (
    cleanup_temp,
    stage_audio,
    temp_audio_dir,
    write_temp_audio,
)

__version__ = "0.1.0"

__all__ = [
    "CORE_FIELDS",
    "DEFAULT_DEVICE_FAMILIES",
    "DEFAULT_LANGUAGE",
    "INPUT_PREVIEW_LIMIT",
    "RELEASE_VERSION",
    "SCHEMA_VERSION",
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
    "normalize_language",
    "parse_device",
    "redact_validation_error",
    "redact_validation_errors",
    "redact_value",
    "require_cuda_available",
    "spec_from_schema",
    "stage_audio",
    "temp_audio_dir",
    "validate_language_code",
    "validation_error_response",
    "write_temp_audio",
]
