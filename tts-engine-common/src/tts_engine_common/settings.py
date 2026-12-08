"""Shared contract for the servers' numeric and boolean environment knobs.

``<PREFIX>_DEVICE`` has had one shared grammar since issue #73, and the servers'
enum-ish variables (``..._BUNDLE``, ``..._CODEC``, ``..._WEIGHTS``) each grew a
local check that refuses to start with a message naming the variable.  What
never got a shared half was the *conversion*: ``int(os.getenv(...))`` and
``float(os.getenv(...))``.  A mistyped ``LUX_TTS_THREADS`` therefore died with
``invalid literal for int() with base 10: 'abc'``, which names the value and
leaves the operator to guess which of a dozen variables held it -- the name only
appears at all because the traceback happens to echo the source line.

The boolean half was worse.  Four places hand-rolled the same one-liner --
``server_breezeBlue._parse_fast_all``, ``server_ming3TTS._parse_bool_env``
(byte-identical to each other) and IndexTTS's two inline ``in ("1", "true",
"yes", "on")`` -- and *none of them ever rejected anything*: ``=ture`` and
``=enabled`` both read as **off**, so a Ming request silently came back
un-normalized instead of the server refusing to start.  Silence is the one
answer a config parser must not give.

So the grammar ("is this text a number / a flag at all?") lives here, and the
posture stays where it always was:

* **range and meaning stay local.**  ``THREADS >= 1``, ``FLOW_GAIN > 0`` and a
  port's usable range are each server's own opinion, checked next to the knob
  that owns it -- exactly as ``_validate_config()`` does today.  ``parse_device``
  splits the same way (grammar here, availability in the server).
* **the accepted spellings are shared.**  ``parse_bool_setting`` accepts one
  documented vocabulary in every server, so an operator who sets ``=on`` gets
  the same answer from all sixteen.

Each helper reads the environment itself and is called once, at module level,
for one knob: passing both the variable name and ``os.getenv(name)`` would
repeat the name, and this package is imported by servers that read all their
config at import time (AGENTS.md rule 3).
"""

from __future__ import annotations

import os

# What counts as yes and no for a boolean knob, matched after stripping and
# lower-casing.  A number pair is in there because every existing tts-serve
# boolean has been documented as ``=1`` / ``=0``, and an operator who writes
# ``yes`` means the same thing -- accepting only one spelling is how the
# hand-rolled version ended up guessing.
TRUE_SPELLINGS: tuple[str, ...] = ("1", "true", "yes", "on")
FALSE_SPELLINGS: tuple[str, ...] = ("0", "false", "no", "off")

BOOL_SPELLINGS: tuple[str, ...] = TRUE_SPELLINGS + FALSE_SPELLINGS


def parse_int_setting(env_var: str, *, default: str, note: str | None = None) -> int:
    """Read one ``<PREFIX>_`` knob that has to be a whole number.

    ``default`` is the *textual* default -- exactly what the variable would have
    to contain to produce it -- so the documented default stays readable in the
    call site instead of hiding as an ``int`` that has to be stringified back.

    Negatives and zero pass the grammar: whether a knob may be zero is the
    server's business, not the parser's (see the module docstring).
    """
    raw = _raw_setting(env_var, default)
    try:
        return int(raw.strip())
    except ValueError:
        raise _reject(env_var, raw, "a whole number", note) from None


def parse_float_setting(env_var: str, *, default: str, note: str | None = None) -> float:
    """Read one ``<PREFIX>_`` knob that has to be a number.

    ``inf`` and ``nan`` are spelled like numbers and parse like numbers, so they
    pass here and get rejected by the server that owns the knob -- the same
    division ``parse_device`` uses between grammar and availability.
    """
    raw = _raw_setting(env_var, default)
    try:
        return float(raw.strip())
    except ValueError:
        raise _reject(env_var, raw, "a number", note) from None


def parse_bool_setting(env_var: str, *, default: str, note: str | None = None) -> bool:
    """Read one ``<PREFIX>_`` knob that has to be a flag -- or refuse.

    This is the behaviour change of issue #100: the four parsers it replaced all
    answered "off" to anything they did not recognise, so a typo disabled a
    feature nobody had decided to disable.  Text outside :data:`BOOL_SPELLINGS`
    raises instead.
    """
    raw = _raw_setting(env_var, default)
    text = raw.strip().lower()
    if text in TRUE_SPELLINGS:
        return True
    if text in FALSE_SPELLINGS:
        return False
    grammar = "one of " + ", ".join(repr(spelling) for spelling in BOOL_SPELLINGS)
    raise _reject(env_var, raw, grammar, note)


def _raw_setting(env_var: str, default: str) -> str:
    """The variable's text, or the default when it is unset.

    An *empty* value stays empty and reaches the caller's grammar, which rejects
    it: ``FOO=`` in an env file is a mistake worth reporting, not a second way
    to spell the default.
    """
    value = os.environ.get(env_var)
    return default if value is None else value


def _reject(env_var: str, raw: str, grammar: str, note: str | None) -> ValueError:
    """Build the one wording every config rejection in tts-serve uses.

    Shaped like ``parse_device``'s so a bad value costs the same one line no
    matter which knob it came from: the variable, what fits, and what arrived.
    """
    reason = f" ({note})" if note else ""
    return ValueError(f"{env_var} must be {grammar}, got {raw!r}{reason}")
