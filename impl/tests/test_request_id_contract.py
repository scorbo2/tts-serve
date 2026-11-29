"""Cross-server conformance tests for the request-id contract (issue #82).

Every server answers with a ``fid``, and until now every server minted it in
the ``SynthesisResponse(...)`` call at the end of the handler -- after the
audio had been generated and after both of its log lines had been written.
Under concurrency (FastAPI runs these sync handlers on a threadpool, and even
the lock-serialized engines log their entry line *before* queueing on the
lock) that produced exactly what the issue reported: four interleaved
``Synthesizing:`` / ``Synthesis complete:`` blocks with no id on any of them,
and a 500 that no client could point at a traceback.

The fix is one function -- ``tts_engine_common.new_request_id()`` -- called on
the first line of ``synthesize()``, and one id used three ways.  What is
asserted once here, for every server:

* the name the server mints with *is* the shared function (identity, exactly
  as with the 422 handler and the WAV encoder), and the handler calls it;
* the mint happens **before** the handler's first log line and before the
  response is built -- the ordering is the entire fix, so it is asserted, not
  documented;
* every log line the request writes (in the handler, and in the request-scoped
  helpers it calls) opens with ``[<fid>] `` and takes ``fid`` as its first
  argument;
* the response's ``fid`` *is* the minted id, and no server mints a second one
  (``uuid`` does not appear in a server module at all);
* every 500 the handler raises names that same id in its detail, so the
  client's report and the traceback it cannot see are the same request.

A new server must be registered in ``SERVER_MODULES`` below;
``test_registeredServersCoverEveryImplServerScript`` fails the gap even when
the new server's own suite passes.
"""

import ast
import inspect
from pathlib import Path

import pytest
from _bootstrap import IMPL_DIR
from helpers import moduleCode
from tts_engine_common import new_request_id

import server_audio8TTS
import server_breezeBlue
import server_chatterbox
import server_dotsTTS
import server_fasterQwen3TTS
import server_indexTTS
import server_kittenTTS
import server_luxTTS
import server_ming3TTS
import server_ming3TTS_moe
import server_omnivoice
import server_pocketTTS
import server_qwen3TTS
import server_qwen3TTS_mlx
import server_voxcpm

SERVER_MODULES = [
    server_chatterbox,
    server_omnivoice,
    server_qwen3TTS,
    server_qwen3TTS_mlx,
    server_fasterQwen3TTS,
    server_dotsTTS,
    server_indexTTS,
    server_luxTTS,
    server_ming3TTS,
    server_ming3TTS_moe,
    server_voxcpm,
    server_breezeBlue,
    server_pocketTTS,
    server_audio8TTS,
    server_kittenTTS,
]
SERVER_IDS = [
    "chatterbox",
    "omnivoice",
    "qwen3-tts",
    "qwen3-tts-mlx",
    "faster-qwen3-tts",
    "dots-tts",
    "index-tts",
    "lux-tts",
    "ming3-tts",
    "ming3-tts-moe",
    "voxcpm",
    "breeze-blue",
    "pocket-tts",
    "audio8-tts",
    "kitten-tts",
]

# The prefix every request-scoped log line opens with.  The bracketed id is
# what a grep for one client's fid matches, so it goes at the front of the
# message rather than at the end where the eye (and grep -l) skips it.
LOG_PREFIX = "[{}] "

# The lazy model loader is called from the handler but is not request-scoped:
# its lines describe the checkpoint being placed on a device, and the first
# request to trigger the load does not own them (nor would it be useful to
# label a 60-second load with an id that dies with the response).
NOT_REQUEST_SCOPED = frozenset({"_get_runtime"})


@pytest.fixture(params=SERVER_MODULES, ids=SERVER_IDS)
def server_module(request):
    """The server module under test."""
    return request.param


def _tree(server_module) -> ast.Module:
    return ast.parse(inspect.getsource(server_module))


def _synthesize(server_module) -> ast.FunctionDef:
    for node in ast.walk(_tree(server_module)):
        if isinstance(node, ast.FunctionDef) and node.name == "synthesize":
            return node
    raise AssertionError(f"{server_module.__name__} has no synthesize() handler")


def _moduleFunctions(server_module) -> dict:
    return {
        node.name: node
        for node in _tree(server_module).body
        if isinstance(node, ast.FunctionDef)
    }


def _loggerCalls(node) -> list:
    """Every ``logger.<level>(...)`` call inside an AST node."""
    return [
        call
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "logger"
    ]


def _requestScopedLogCalls(server_module) -> list:
    """Log lines written for one request: the handler's, plus its helpers'.

    Helpers are followed transitively (a guard living outside the handler is
    still writing a line for that one request), stopping at the loader.
    """
    functions = _moduleFunctions(server_module)
    seen, pending, found = set(), [_synthesize(server_module)], []

    while pending:
        current = pending.pop()
        for call in _loggerCalls(current):
            found.append(call)
        for call in ast.walk(current):
            if not isinstance(call, ast.Call):
                continue
            name = getattr(call.func, "id", None) or getattr(call.func, "attr", None)
            if name in functions and name not in NOT_REQUEST_SCOPED and name not in seen:
                seen.add(name)
                pending.append(functions[name])
    return found


def _formatString(call):
    return call.args[0].value if call.args and isinstance(call.args[0], ast.Constant) else None


def _mintLine(server_module):
    """The ``fid = new_request_id()`` assignment inside the handler."""
    for node in ast.walk(_synthesize(server_module)):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and getattr(node.value.func, "id", None) == "new_request_id"
        ):
            return node
    return None


def _responseConstruction(server_module):
    return [
        call
        for call in ast.walk(_synthesize(server_module))
        if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "SynthesisResponse"
    ]


# ---------------------------------------------------------------------------
# Registration: every impl/server_*.py is covered by this contract.
# ---------------------------------------------------------------------------


def test_registeredServersCoverEveryImplServerScript():
    # GIVEN the server scripts on disk,
    # THEN this contract's registry covers exactly those modules -- the same
    # trap test_language_contract / test_device_contract document.
    on_disk = sorted(path.stem for path in Path(IMPL_DIR).glob("server_*.py"))
    assert sorted(module.__name__ for module in SERVER_MODULES) == on_disk


# ---------------------------------------------------------------------------
# Minting: one shared function, called at request entry.
# ---------------------------------------------------------------------------


def test_serverImportsSharedMinter(server_module):
    # GIVEN a server that has to produce a request id,
    # THEN the name it produces it with is the one shared function -- not a
    # per-server uuid call that can drift in shape or in *when* it runs:
    assert getattr(server_module, "new_request_id", None) is new_request_id, (
        f"{server_module.__name__} must import new_request_id from tts_engine_common"
    )


def test_serverMintsTheIdInItsHandler(server_module):
    # GIVEN the identity check above proves the name exists -- it could still
    # be dead weight next to a hand-rolled mint,
    # THEN the handler must actually call it and bind the result to `fid`:
    assert _mintLine(server_module) is not None, (
        f"{server_module.__name__}.synthesize() must do `fid = new_request_id()`"
    )


def test_noServerMintsIdsWithItsOwnUuid(server_module):
    # GIVEN the shared minter,
    # THEN `uuid` has no business in a server module at all: a server that
    # keeps its own import is a server that kept its own mint (and the fid in
    # the response would again be a different id from the ones in the log).
    code = moduleCode(server_module)
    assert "uuid" not in code, f"{server_module.__name__} still mints ids itself"


def test_idIsMintedBeforeTheFirstLogLine(server_module):
    # GIVEN the whole complaint of issue #82 is that the id arrived after the
    # lines it should have labelled,
    # THEN the mint must precede every request-scoped log call in the module:
    mint = _mintLine(server_module)
    assert mint is not None
    for call in _requestScopedLogCalls(server_module):
        assert mint.lineno < call.lineno, (
            f"{server_module.__name__} logs at line {call.lineno} before "
            f"minting its id at line {mint.lineno}"
        )


def test_idIsMintedBeforeTheResponseIsBuilt(server_module):
    # GIVEN a response is built at the end of the handler,
    # THEN the mint still comes first (a mint below the return would mean the
    # handler gave up trying to label anything):
    mint = _mintLine(server_module)
    assert mint is not None
    for call in _responseConstruction(server_module):
        assert mint.lineno < call.lineno, (
            f"{server_module.__name__} mints its id after building a response"
        )


# ---------------------------------------------------------------------------
# Logging: every line a request writes names that request.
# ---------------------------------------------------------------------------


def test_everyRequestScopedLogLineIsLabelled(server_module):
    # GIVEN four clients in flight at once,
    # THEN each of the three log lines per request (and any extra the engine
    # earns along the way) opens with the bracketed id and passes `fid` first:
    calls = _requestScopedLogCalls(server_module)
    assert calls, f"{server_module.__name__}.synthesize() logs nothing at all"

    for call in calls:
        template = _formatString(call)
        assert template is not None, (
            f"{server_module.__name__} logs at line {call.lineno} with a "
            "non-literal message; the contract cannot see the id in it"
        )
        assert template.startswith(LOG_PREFIX), (
            f"{server_module.__name__} line {call.lineno} does not open with "
            f"the request id: {template[:50]!r}"
        )
        assert len(call.args) > 1 and isinstance(call.args[1], ast.Name) and call.args[1].id == "fid", (
            f"{server_module.__name__} line {call.lineno} does not pass the "
            "minted fid as its first argument"
        )


def test_handlerLogsTheThreeLifecycleLines(server_module):
    # GIVEN the entry / completion / failure lines are the correlation the
    # issue asked for,
    # THEN all three must exist (a renamed or dropped line silently removes
    # the correlation the issue asked for):
    messages = [_formatString(call) or "" for call in _requestScopedLogCalls(server_module)]
    joined = "\n".join(messages)
    for milestone in ("Synthesizing", "Synthesis complete", "Synthesis failed"):
        assert any(milestone in message for message in messages), (
            f"{server_module.__name__} no longer logs {milestone!r}; "
            f"lines seen: {joined[:200]!r}"
        )


# ---------------------------------------------------------------------------
# Response + errors: the id the client holds is the id in the log.
# ---------------------------------------------------------------------------


def test_responseEchoesTheMintedId(server_module):
    # GIVEN the client receives a `fid`,
    # THEN it must be the very id the handler minted -- not a second mint at
    # response time, which is what made the logged lines unattributable:
    constructions = _responseConstruction(server_module)
    assert constructions, f"{server_module.__name__} builds no SynthesisResponse"
    for call in constructions:
        fidArg = next((kw for kw in call.keywords if kw.arg == "fid"), None)
        assert fidArg is not None, f"{server_module.__name__} response omits fid"
        assert isinstance(fidArg.value, ast.Name) and fidArg.value.id == "fid", (
            f"{server_module.__name__} response must carry the id the handler "
            "minted, not a freshly generated one"
        )


def test_everyServerErrorNamesTheRequest(server_module):
    # GIVEN a 500 whose body is the only thing the client keeps,
    # THEN it must name the id whose traceback the client cannot see:
    for call in ast.walk(_synthesize(server_module)):
        if not (isinstance(call, ast.Call) and getattr(call.func, "id", "") == "HTTPException"):
            continue
        status = next((kw for kw in call.keywords if kw.arg == "status_code"), None)
        if status is None or ast.unparse(status.value) != "500":
            continue
        detail = next((kw for kw in call.keywords if kw.arg == "detail"), None)
        assert detail is not None, f"{server_module.__name__} raises a bare 500"
        names = {node.id for node in ast.walk(detail.value) if isinstance(node, ast.Name)}
        assert "fid" in names, (
            f"{server_module.__name__} line {call.lineno} answers a 500 without "
            "the request id the log lines are labelled with"
        )
