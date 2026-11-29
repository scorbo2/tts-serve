"""Cross-server guard: one payload valve, and prose about it that divides.

Two related failures, one mechanism.

**Issue #84 (the lies).** Every server caps ``audio_base64`` at ten million
base64 characters and, beside that constant, tells the reader how many seconds
of audio that is -- because "10M characters" is not a number anyone can size an
upload against.  That translation was hand-typed prose, so ten of the fifteen
servers had it wrong: eight said "~5 min of 24 kHz audio" where the cap holds
~156 s, IndexTTS said "~7 min of 22.05 kHz" for 170 s, and dots.tts said
"~2.5 min of 48 kHz" for 78 s.  A client that believed them built a payload
roughly twice what the server would accept, and the wrong figure sits where a
reader is guaranteed to look.

**The copy problem behind it.** Fifteen modules each re-typed the same literal,
so there were fifteen chances to be wrong about it and no place to be right.
The number now lives once, as ``tts_engine_common.MAX_AUDIO_B64_CHARS``, and a
server borrows it -- which also means ``/capabilities`` (which derives the
field's ``max_length`` from the Pydantic model, D4) and the comment beside the
constant cannot drift apart by living in different files.

What is asserted once here, for every ``impl/server_*.py``:

* ``MAX_AUDIO_B64_LEN`` is assigned the shared ``MAX_AUDIO_B64_CHARS`` and the
  module actually imports that name from the shared package -- no private copy,
  no runtime-computed valve that neither comment nor test could pin;
* every ``*audio_base64`` field carries the valve, so a new bulk field cannot
  dodge it;
* the comment above the constant states a duration claim (``~156 s of 24 kHz``)
  whose arithmetic agrees with ``pcm_seconds_for_b64_chars()`` -- the claim
  names its own sample rate, so it is checked against no table and no server
  import, and "~5 min of 24 kHz audio" refutes itself;
* if the comment quotes the decoded size in MB, that figure is right too.

Duration claims that name no sample rate (a truncation window, an engine's hard
cut) are not payload claims, and are left alone.

The scan is source-level on purpose, exactly like ``test_constant_contract.py``:
it imports no server, so it needs no engine package, no torch stub and no
pinned environment, and it still scans a server that would not import here.
New servers are picked up by the glob -- there is nothing to register here.
"""

import ast
import re
from pathlib import Path

import pytest
from _bootstrap import IMPL_DIR
from tts_engine_common import MAX_AUDIO_B64_CHARS, pcm_seconds_for_b64_chars

# The name a server declares locally and the shared name it must borrow.  The
# local name stays so each server keeps its own comment next to its own sample
# rate; only the *number* is no longer its own.
_LOCAL_CAP = "MAX_AUDIO_B64_LEN"
_SHARED_CAP = "MAX_AUDIO_B64_CHARS"
_SHARED_PACKAGES = {"tts_engine_common", "tts_engine_common.core"}

# How far a rounded figure may sit from the arithmetic ("~78 s" for 78.125 s).
# Loose enough to forgive rounding, far too tight to forgive the 1.9x-2.5x
# claims this test was written for.
TOLERANCE = 0.03

# The sentence every server's payload comment opens with.  Scanning from here
# keeps the claim check pointed at the payload and away from whatever other
# durations the neighbouring constants document.
_ANCHOR = "sanity valve for the request payload"

# "~156 s of 24 kHz", "~2.6 minutes of 48 kHz".  The sample rate is part of the
# claim so the claim can be checked without knowing which engine wrote it.
_DURATION_CLAIM = re.compile(
    r"(?P<value>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>seconds?|secs?|s|minutes?|mins?)\b"
    r"\s+of\s+(?P<khz>\d+(?:\.\d+)?)\s*khz",
    re.IGNORECASE,
)

# "~7.5 MB" -- the decoded container size, where a comment quotes it.
_MEGABYTE_CLAIM = re.compile(r"(?P<value>\d+(?:\.\d+)?)\s*mb\b", re.IGNORECASE)


def _server_scripts():
    return sorted(IMPL_DIR.glob("server_*.py"))


def _payload_cap_assignment(tree: ast.Module):
    """Return ``(value_node, lineno)`` for a module's ``MAX_AUDIO_B64_LEN``.

    The assigned *expression* is what matters: borrowing the fleet's constant
    assigns a bare name, while a module that grew its own number assigns a
    literal or an expression.  This test hands that node back rather than
    guessing, because "who owns this number" is the question being asked.
    """
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(isinstance(t, ast.Name) and t.id == _LOCAL_CAP for t in targets):
            return node.value, node.lineno
    return None


def _names_imported_from_shared_package(tree: ast.Module) -> set:
    """Return the names a module takes from ``tts_engine_common`` (or ``.core``)."""
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in _SHARED_PACKAGES:
            imported |= {alias.name for alias in node.names}
    return imported


def _comment_block_above(lines, assign_lineno: int) -> str:
    """Return the contiguous ``#`` lines directly above an assignment.

    Stops at the first blank or code line, so the reasoning attached to the
    constant declared *above* is not read as reasoning about this one.  Lines
    are joined with a space, so a claim wrapped across two comment lines is
    still one sentence.
    """
    collected = []
    index = assign_lineno - 2  # lines is 0-based, assign_lineno is 1-based
    while index >= 0 and lines[index].lstrip().startswith("#"):
        collected.insert(0, lines[index].lstrip().lstrip("#").strip())
        index -= 1
    return " ".join(collected)


def _parse(script: Path):
    """Return ``(value_node, comment_or_None, tree, source)`` for a server.

    ``value_node`` is None when the server declares no ``MAX_AUDIO_B64_LEN``:
    it has some other way of refusing a 400 MB body and this test has no
    opinion on that -- the tests that check its prose skip instead.
    """
    source = script.read_text()
    tree = ast.parse(source)
    assignment = _payload_cap_assignment(tree)
    if assignment is None:
        return None, None, tree, source
    value, lineno = assignment
    block = _comment_block_above(source.splitlines(), lineno)
    anchor = block.lower().find(_ANCHOR)
    return value, block[anchor:] if anchor >= 0 else None, tree, source


def _seconds_of(claim: re.Match) -> float:
    value = float(claim.group("value"))
    return value * 60 if claim.group("unit").lower().startswith("m") else value


def _assigned_name(value: ast.expr) -> str | None:
    """Return the bare name a module assigns to its payload cap, if any."""
    return value.id if isinstance(value, ast.Name) else None


@pytest.mark.parametrize("script", _server_scripts(), ids=lambda s: s.name)
def test_maxAudioB64Len_isTheSharedFleetConstant_notAPrivateCopy(script):
    # GIVEN what this server assigns to its own payload-valve name,
    value, _, tree, _ = _parse(script)
    if value is None:
        pytest.skip(f"{script.name} declares no {_LOCAL_CAP}")

    # THEN it names the shared constant rather than keeping its own literal:
    # fifteen copies of one number is fifteen chances to document it wrongly,
    # which is precisely what happened (#84).
    assigned = _assigned_name(value)
    assert assigned == _SHARED_CAP, (
        f"{script.name} sets {_LOCAL_CAP} to "
        f"{ast.dump(value) if assigned is None else assigned!r}; the payload "
        f"valve is tts_engine_common.{_SHARED_CAP} -- re-typing it here is the "
        f"shape that let fifteen comments disagree with one number."
    )

    # AND it really imports that name from the shared package, so the assignment
    # above cannot be satisfied by a local lookalike.
    assert _SHARED_CAP in _names_imported_from_shared_package(tree), (
        f"{script.name} names {_SHARED_CAP} but never imports it from "
        f"{' or '.join(sorted(_SHARED_PACKAGES))}."
    )


@pytest.mark.parametrize("script", _server_scripts(), ids=lambda s: s.name)
def test_maxAudioB64Len_comment_durationClaim_matchesItsOwnSampleRate(script):
    # GIVEN this server's payload-cap comment, read out of its source,
    value, comment, _, _ = _parse(script)
    if value is None:
        pytest.skip(f"{script.name} declares no {_LOCAL_CAP}")

    # THEN the comment exists and opens the way every other server's does, so
    # what follows is about the payload and not about a neighbouring constant,
    assert comment is not None, (
        f'{script.name}: {_LOCAL_CAP} has no comment opening with '
        f'"{_ANCHOR}" -- the seconds figure is the part a client reads.'
    )

    # AND it states at least one duration claim naming its sample rate,
    claims = list(_DURATION_CLAIM.finditer(comment))
    assert claims, (
        f'{script.name}: nothing like "~156 s of 24 kHz" in '
        f'"{comment[:120]}" -- 10M base64 characters is not a duration, and the '
        f"servers that guessed were out by up to 2.5x (#84)."
    )

    # AND every claim is the honest duration for the rate that claim names,
    dishonest = []
    for claim in claims:
        honest = pcm_seconds_for_b64_chars(
            MAX_AUDIO_B64_CHARS, int(float(claim.group("khz")) * 1000)
        )
        stated = _seconds_of(claim)
        if abs(stated - honest) > honest * TOLERANCE:
            dishonest.append(
                f'"{claim.group(0)}" -- the cap holds {honest:.0f} s, '
                f"the comment says {stated:.0f} s ({stated / honest:.1f}x)"
            )
    assert not dishonest, f"{script.name} advertises more audio than its cap holds: {dishonest}"


@pytest.mark.parametrize("script", _server_scripts(), ids=lambda s: s.name)
def test_maxAudioB64Len_comment_megabyteClaim_matchesCap(script):
    # GIVEN the same comment and the decoded size it may quote,
    value, comment, _, _ = _parse(script)
    if value is None or comment is None:
        pytest.skip(f"{script.name} documents no payload comment")

    # THEN a quoted "~7.5 MB" really is the cap in bytes (base64 grows four
    # characters per three bytes), so raising the shared constant cannot leave
    # the old megabytes behind as a second, quieter lie,
    honest_mb = MAX_AUDIO_B64_CHARS * 3 / 4 / 1_000_000
    dishonest = [
        claim.group(0)
        for claim in _MEGABYTE_CLAIM.finditer(comment)
        if abs(float(claim.group("value")) - honest_mb) > honest_mb * TOLERANCE
    ]
    assert not dishonest, (
        f"{script.name} quotes {dishonest} but {MAX_AUDIO_B64_CHARS} base64 "
        f"characters decode to {honest_mb:.1f} MB"
    )


@pytest.mark.parametrize("script", _server_scripts(), ids=lambda s: s.name)
def test_bulkAudioFields_everyOneCarriesThePayloadValve(script):
    # GIVEN every request field this server treats as a bulk audio upload,
    value, _, _, _ = _parse(script)
    if value is None:
        pytest.skip(f"{script.name} declares no {_LOCAL_CAP}")
    tree = ast.parse(script.read_text())
    bulk_fields = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Name):
            continue
        if not node.target.id.endswith("audio_base64") or not isinstance(node.value, ast.Call):
            continue
        limits = {kw.arg: kw.value for kw in node.value.keywords if kw.arg}
        bulk_fields.append((node.target.id, limits.get("max_length")))

    # THEN each one is capped by the payload valve (directly, or through this
    # module's alias): an uncapped base64 field is an unbounded request body,
    # and one with its own private ceiling is a second limit nobody documented.
    uncapped = [
        name
        for name, limit in bulk_fields
        if _assigned_name(limit) not in (_LOCAL_CAP, _SHARED_CAP)
    ]
    assert not uncapped, (
        f"{script.name}: field(s) {uncapped} lack "
        f"max_length={_LOCAL_CAP} -- {ast.unparse(value)} is the fleet's valve."
    )


def test_fleetValve_isStillBorrowedAndNotNullified():
    # GIVEN what every scanned server assigns to its payload valve,
    borrowed = set()
    for script in _server_scripts():
        value = _parse(script)[0]
        if value is not None:
            borrowed.add(_assigned_name(value))

    # THEN the shared constant is still the thing being borrowed, and this
    # file's expectations are still measuring a real number rather than an
    # empty scan: a fleet that stopped declaring the valve would silently pass
    # every skipped test above.
    assert borrowed == {_SHARED_CAP}, f"servers assign {borrowed} to {_LOCAL_CAP}"
    assert isinstance(MAX_AUDIO_B64_CHARS, int) and MAX_AUDIO_B64_CHARS > 0
