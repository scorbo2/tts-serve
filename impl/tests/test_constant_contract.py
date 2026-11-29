"""Cross-server guard: a module-level constant must be read by its own module.

Issue #79 found ``MAX_PROMPT_DURATION_S`` in the Pocket TTS server: it
mirrored the engine's 30 s prompt window, no line of code ever read it, and
the figure the server actually advertises lived in hand-written sentences
either side of it.  A constant nothing reads cannot keep that prose honest --
it can only age.  (The window itself is a literal inside the engine's
``get_state_for_audio_prompt``, so there was nothing to import: the number
belonged in the sentence stating it and nowhere else.)

What is asserted once here, for every ``impl/server_*.py``:

* every module-level ``UPPER_CASE`` constant is *loaded* at least once by the
  module declaring it -- in code, not in a comment or a docstring.  ``ast``
  sees f-strings, class bodies and annotations, and ignores prose;
* constants that exist as **declared posture for a cross-server contract
  test** are exempted by name, each with the reader named -- so a future
  private copy of somebody else's number cannot join the exemption list by
  accident.

The scan is source-level on purpose: it imports nothing, so it needs no
engine package, no torch stub and no pinned environment, and it still scans a
server that would fail to import on this box.  New servers are picked up by
the glob -- there is nothing to register here.
"""

import ast
import re

import pytest
from _bootstrap import IMPL_DIR

# Module-level constants: fully upper-case, optionally privately named
# (``_SUPPORTED_WEIGHTS`` is just as able to rot as ``SEED_MAX``).  Type
# aliases such as ``PresetVoice`` are deliberately out of scope: they are read
# by pydantic at class-creation time and never masquerade as a documented
# limit.
_CONSTANT_NAME = re.compile(r"^_?[A-Z][A-Z0-9_]*$")

# Constants read from *outside* the module by a cross-server contract test.
# These are posture declarations, not dead weight (docs/01 decision D8): the
# whole point of ``DEVICE_ALLOW_INDEX = False`` is that a test outside the
# module can compare what the server claims to what its ``parse_device()``
# call actually accepts.  Explicit, with the reader named per name -- adding
# to this list should be an argument, not a reflex.
_DECLARED_FOR_CONTRACT_TESTS = {
    "DEVICE_ENV": "test_device_contract.py: names the knob (and None == no knob)",
    "DEVICE_ALLOW_INDEX": (
        "test_device_contract.py: asserted against the real parse_device() call"
    ),
    "DEVICE_ENGINE_RESOLVES": "test_device_contract.py: selects the availability guard",
}


def _server_scripts():
    return sorted(IMPL_DIR.glob("server_*.py"))


def _declared_constants(tree: ast.Module) -> dict:
    """Return {name: lineno} for the module-level constants ``tree`` declares."""
    declared = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name) and _CONSTANT_NAME.match(target.id):
                declared.setdefault(target.id, target.lineno)
    return declared


def _loaded_names(tree: ast.Module) -> set:
    """Return every name the code in ``tree`` reads (prose does not count)."""
    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }


@pytest.mark.parametrize(
    "script", _server_scripts(), ids=lambda script: script.name
)
def test_moduleLevelConstants_declaredInAServerAreReadByThatServer(script):
    # GIVEN the server's source, parsed rather than imported,
    tree = ast.parse(script.read_text())
    declared = _declared_constants(tree)
    loaded = _loaded_names(tree)

    # WHEN we drop the constants the module reads itself and the posture
    # declarations consumed by a contract test,
    unread = sorted(
        f"{name} (line {line})"
        for name, line in declared.items()
        if name not in loaded and name not in _DECLARED_FOR_CONTRACT_TESTS
    )

    # THEN nothing is left: a declared constant is either used here or its
    # external reader is named above.  The unread remainder is a number with
    # no power to keep the docs that repeat it honest (issue #79).
    assert not unread, f"{script.name} declares constant(s) no code reads: {unread}"


def test_contractTestExemptions_areStillDeclaredBySomeServer():
    # GIVEN every module-level constant declared across all servers,
    declared = set()
    for script in _server_scripts():
        declared |= set(_declared_constants(ast.parse(script.read_text())))

    # THEN each exemption names a constant that is still declared somewhere:
    # an exemption outliving its constant would quietly excuse the next dead
    # constant that happens to reuse the name.
    stale = sorted(set(_DECLARED_FOR_CONTRACT_TESTS) - declared)
    assert not stale, f"exempted names no server declares any more: {stale}"
