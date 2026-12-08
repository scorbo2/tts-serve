"""Cross-server conformance tests for the numeric/boolean environment knobs.

Every server reads a handful of variables out of the environment before it has
done anything useful: the port it will bind, LuxTTS's thread count, VelvetVoice's
flow gain, the four flags IndexTTS / BreezeBlue / Ming3TTS / PocketTTS use to
turn features on.  Until issue #100 each of those was converted locally --
``int(os.getenv(...))``, ``float(os.getenv(...))`` and four hand-rolled copies of
``raw.strip().lower() in ("1", "true", "yes", "on")`` -- which produced two
distinct failures:

* a mistyped number died inside a builtin, reporting the *value* and not the
  variable (``invalid literal for int() with base 10: 'abc'``);
* a mistyped flag was not a failure at all.  ``MING3_TTS_TEXT_NORMALIZATION=ture``
  read as "off" and the server came up healthy and un-normalized.

The grammar now lives in ``tts_engine_common.settings``; range checks stay beside
the knob that owns them, exactly as ``parse_device`` leaves availability to the
servers (docs/01 D8).  What this file checks, for every script in ``impl/``:

* no server converts an environment variable with a bare ``int()``/``float()``;
* no server re-pastes the boolean vocabulary;
* every server reads ``<PREFIX>_PORT`` through the shared parser into a module
  level ``PORT``, which is what makes a mistyped port a startup error rather than
  an ``__main__``-time surprise after ``import uvicorn``;
* for every knob any server declares, feeding it text that is neither a number
  nor a flag makes the *import* fail, with a message that names the variable in
  the shared shape (``<VAR> must be ...``).

Like ``test_constant_contract`` and ``test_payload_cap_contract``, this file
registers nothing: it walks every ``impl/server_*.py`` on disk, so a new engine
cannot pass its own suite while being covered by none of this.

The runtime probes run in a subprocess because the servers read their
environment at *import* time (AGENTS.md rule 3), and re-importing in-process
would also replay the pydantic core-schema caching that
``test_language_contract`` exists to guard.
"""

import ast
import os
import subprocess
import sys
from functools import lru_cache

import pytest
from _bootstrap import COMMON_SRC, IMPL_DIR, STUBS_DIR
from helpers import finalStderrLine, serverScriptStems

# Text that is neither a number nor a flag, so the same probe covers every knob
# regardless of which shared parser owns it.
_JUNK = "not-a-setting"

# Spellings that mean "look it up in the environment".
_ENV_READ_SPELLINGS = ("getenv", "get")


@lru_cache(maxsize=None)
def _source(stem: str) -> str:
    """One server script's text, read from disk at most once per run.

    Cached because half a dozen parametrized tests ask every script for the same
    text; nothing in this file writes to ``impl/``, so a cached read cannot go
    stale under it.
    """
    return (IMPL_DIR / f"{stem}.py").read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def _tree(source: str) -> ast.Module:
    """One parse per source text, shared by every scan in this file.

    Without it the scans below each call ``ast.parse`` on their own, which is
    hundreds of parses of sixteen unchanged files per run.  Sharing one tree also
    keeps the scans comparable: a node found here can be identified by identity
    across them, which is how the port check knows the call it matched is the one
    the knob list matched.
    """
    return ast.parse(source)


def _settingCalls(source: str) -> list[tuple[str, ast.Call]]:
    """Every ``parse_*_setting(...)`` call in a server source, with its parser name.

    The one place this file decides what a shared setting parse looks like; the
    knob list and the module-level port check both read this, so they cannot
    disagree about what counts as a knob.
    """
    found = []
    for node in ast.walk(_tree(source)):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        parser = node.func.id
        if parser.startswith("parse_") and parser.endswith("_setting"):
            found.append((parser, node))
    return found


def _firstArgumentLiteral(call: ast.Call):
    """The call's first argument if it is a literal, else ``None``.

    A server that built a variable name at runtime would be doing something no
    server here does, and would show up as a missing knob in the tests below
    rather than being silently skipped.
    """
    first = call.args[0] if call.args else None
    return first.value if isinstance(first, ast.Constant) else None


def _parsedSettings(source: str) -> list[tuple[str, str]]:
    """``(parser, env var)`` for every shared setting parse in a server source."""
    found = []
    for parser, call in _settingCalls(source):
        name = _firstArgumentLiteral(call)
        if isinstance(name, str):
            found.append((parser, name))
    return found


def _readsEnvironmentInline(node: ast.Call) -> bool:
    """Whether a call reaches into the environment anywhere inside its arguments.

    Both shapes count: ``os.getenv("X")`` / ``os.environ.get("X")`` are calls,
    while ``os.environ["X"]`` is a subscript -- which is why the walk examines
    subscripts as well as calls.
    """
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            callee = child.func
            spelling = (
                callee.attr
                if isinstance(callee, ast.Attribute)
                else callee.id
                if isinstance(callee, ast.Name)
                else ""
            )
            if spelling in _ENV_READ_SPELLINGS:
                return True
        elif isinstance(child, ast.Subscript) and _isEnviron(child.value):
            return True
    return False


def _isEnviron(node: ast.expr) -> bool:
    return isinstance(node, ast.Attribute) and node.attr == "environ"


def _builtinConversionsOfEnvVars(source: str) -> list[str]:
    """Source segments where ``int(...)``/``float(...)`` convert an env read.

    This is the shape issue #100 removed: the conversion belongs to a builtin, so
    the message belongs to a builtin too and never names the variable.
    """
    offenders = []
    for node in ast.walk(_tree(source)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("int", "float")
            and _readsEnvironmentInline(node)
        ):
            offenders.append(ast.get_source_segment(source, node) or node.func.id)
    return offenders


def _moduleLevelPortAssignment(source: str, port_var: str) -> ast.Assign | None:
    """The top-level ``PORT = parse_int_setting("<PREFIX>_PORT", ...)`` statement.

    Searching the text for ``"PORT = parse_int_setting("`` instead would be
    satisfied by a comment saying that, and -- more usefully -- by that very
    statement sitting inside ``if __name__ == "__main__"``, which is the shape
    D11 moved the port *out* of (docs/01 §5.4).  So only an assignment in the
    module body counts, and the call it assigns is matched against the same
    setting parses the knob list is built from.
    """
    parsesThisPort = {
        id(call)
        for parser, call in _settingCalls(source)
        if parser == "parse_int_setting" and _firstArgumentLiteral(call) == port_var
    }
    for node in _tree(source).body:
        if not isinstance(node, ast.Assign) or id(node.value) not in parsesThisPort:
            continue
        if any(isinstance(t, ast.Name) and t.id == "PORT" for t in node.targets):
            return node
    return None


def _importWith(stem: str, env: dict) -> subprocess.CompletedProcess:
    full = dict(os.environ)
    full.update(env)
    full["PYTHONPATH"] = os.pathsep.join([str(COMMON_SRC), str(IMPL_DIR), str(STUBS_DIR)])
    return subprocess.run(
        [sys.executable, "-c", f"import {stem}"],
        env=full,
        capture_output=True,
        text=True,
        timeout=120,
    )


# Every (script, env var) pair the servers declare, flattened for parametrization.
_ALL_KNOBS = [
    (stem, name) for stem in serverScriptStems() for _, name in _parsedSettings(_source(stem))
]


# ---------------------------------------------------------------------------
# Source shape: the conversion belongs to the shared parser, not the server.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stem", serverScriptStems())
def test_serverConvertsNoEnvVarWithABuiltinIntOrFloat(stem):
    # GIVEN a server script,
    # WHEN its source is searched for builtin conversions of an env read,
    # THEN there are none: the message an operator sees has to name the variable,
    # and int()/float() only ever name the value.
    source = _source(stem)
    assert _builtinConversionsOfEnvVars(source) == []


@pytest.mark.parametrize("stem", serverScriptStems())
def test_serverDoesNotRepasteTheBooleanVocabulary(stem):
    # GIVEN a server script,
    # WHEN its source is searched for the hand-rolled flag vocabulary,
    # THEN it is absent.  Four servers had a copy of that one-liner and all four
    # answered "off" to a typo; a fifth copy is what this guards against, so the
    # check is on the quoted membership test rather than on a name.
    source = _source(stem)
    assert '"1", "true", "yes", "on"' not in source
    assert "'1', 'true', 'yes', 'on'" not in source


@pytest.mark.parametrize("stem", serverScriptStems())
def test_serverReadsItsPortThroughTheSharedParser(stem):
    # GIVEN the shared setting parses this server performs,
    source = _source(stem)
    ports = [name for _, name in _parsedSettings(source) if name.endswith("_PORT")]

    # THEN exactly one of them is the port,
    assert len(ports) == 1, f"{stem} parses {ports} port variables; expected exactly one"

    # AND it is assigned to PORT at module level, not merely mentioned: reading
    # it at import is what makes the runtime probe below able to see it, and an
    # assignment inside `if __name__ == "__main__"` (past an `import uvicorn` no
    # GPU-free box even has) would satisfy a text search while parsing nothing on
    # import at all.
    assert _moduleLevelPortAssignment(source, ports[0]) is not None, (
        f"{stem} must assign PORT = parse_int_setting({ports[0]!r}, ...) at module "
        "level; the same statement inside `if __name__ == \"__main__\"` never runs "
        "on import (docs/01 D11, §5.4)"
    )


def test_everyServerDeclaresAtLeastOneSharedSetting():
    # GIVEN every server script on disk,
    # THEN none of them is still reading a number or a flag directly.  A server
    # with zero parsed settings has no port, which is the shape of a server that
    # forgot to be bound by this contract.
    uncovered = [stem for stem in serverScriptStems() if not _parsedSettings(_source(stem))]
    assert uncovered == []


def test_theSourceScansDetectTheShapesThisContractForbids():
    # GIVEN a server written the way the fleet used to write them: two builtin
    # conversions of env reads (one ``getenv``, one ``environ[...]``) and a
    # pasted copy of the flag vocabulary,
    before_the_fleet_shared_this = (
        "import os\n"
        "PORT = int(os.getenv('SOME_TTS_PORT', '7500'))\n"
        "THREADS = int(os.environ['SOME_TTS_THREADS'])\n"
        "FAST = os.getenv('SOME_TTS_FAST', '').strip().lower()"
        " in ('1', 'true', 'yes', 'on')\n"
    )

    # WHEN this file's own scans run on it,
    # THEN both conversions and the vocabulary are reported.  A scan that matches
    # nothing would be the same silent gap as a server that skips registration, so
    # the scanner is tested rather than trusted.
    offenders = _builtinConversionsOfEnvVars(before_the_fleet_shared_this)
    assert len(offenders) == 2, offenders
    assert _parsedSettings(before_the_fleet_shared_this) == []
    assert "'1', 'true', 'yes', 'on'" in before_the_fleet_shared_this


def test_thePortScanAcceptsOnlyTheModuleLevelAssignment():
    # GIVEN the three ways a server could contain the right-looking port parse:
    # correctly at module level, merely commented out, and correctly written but
    # nested inside `__main__` (the shape D11 removed),
    at_module_level = (
        "PORT = parse_int_setting('SOME_TTS_PORT', default='7500')\n"
    )
    commented_out = (
        "# PORT = parse_int_setting('SOME_TTS_PORT', default='7500')\n"
    )
    inside_main = (
        'if __name__ == "__main__":\n'
        "    PORT = parse_int_setting('SOME_TTS_PORT', default='7500')\n"
    )

    # WHEN this file's port scan runs on each,
    # THEN only the module-level assignment counts -- every one of these three
    # contains the literal text "PORT = parse_int_setting(", so a text search
    # would pass all three, including the one where the port is never parsed on
    # import.
    assert _moduleLevelPortAssignment(at_module_level, "SOME_TTS_PORT") is not None
    assert _moduleLevelPortAssignment(commented_out, "SOME_TTS_PORT") is None
    assert _moduleLevelPortAssignment(inside_main, "SOME_TTS_PORT") is None


# ---------------------------------------------------------------------------
# Runtime: junk in any knob refuses to start the process, naming the knob.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stem,env_var", _ALL_KNOBS, ids=[f"{stem}::{var}" for stem, var in _ALL_KNOBS]
)
def test_junkValueRefusesToImportTheServer(stem, env_var):
    # GIVEN the server's own documented default for every other variable (the
    # _bootstrap pinning a pytest run gets is reproduced by importing normally;
    # here the subprocess inherits the ambient environment, which the servers
    # default identically),
    # WHEN the knob holds text that is neither a number nor a flag,
    # THEN importing the server fails, and the last line -- the one an operator
    # actually reads -- names the variable in the shared shape.
    result = _importWith(stem, {env_var: _JUNK})
    assert result.returncode != 0, (
        f"{stem} accepted {env_var}={_JUNK!r} instead of refusing to start"
    )
    message = finalStderrLine(result)
    assert f"{env_var} must be " in message, message


@pytest.mark.parametrize("stem", serverScriptStems())
def test_defaultEnvironmentImportsTheServer(stem):
    # GIVEN the same subprocess import with no knob overridden at all,
    # THEN it succeeds: the test above is only meaningful if the failure it sees
    # is the knob's and not something the ambient environment already broke.
    result = _importWith(stem, {})
    assert result.returncode == 0, result.stderr[-2000:]
