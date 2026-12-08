"""Tests for the shared environment-knob grammar in ``tts_engine_common.settings``.

Issue #100 moved the ``int(os.getenv(...))`` / ``float(os.getenv(...))`` and the
four hand-rolled boolean one-liners out of the servers and into one place, so
the questions these tests ask are the ones the servers used to answer
differently: does a bad value name its variable, and does an unrecognised flag
refuse to start the process instead of quietly reading as "off"?

What stays *out* of these tests on purpose: range checks (``THREADS >= 1``,
``FLOW_GAIN > 0``, ports in range).  Those are each engine's own opinion and live
beside the knob that owns them, exactly like device availability lives in the
servers rather than in ``parse_device``.
"""

from __future__ import annotations

import math

import pytest

from tts_engine_common.settings import (
    BOOL_SPELLINGS,
    FALSE_SPELLINGS,
    TRUE_SPELLINGS,
    parse_bool_setting,
    parse_float_setting,
    parse_int_setting,
)

ENV = "SOME_TTS_PORT"


def _set(monkeypatch, value: str | None) -> None:
    """Put the knob in the environment, or remove it (``None`` = unset)."""
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)


class TestParseIntSetting:
    @pytest.mark.parametrize(
        "text,expected",
        [("7500", 7500), (" 8500 ", 8500), ("0", 0), ("-1", -1)],
    )
    def test_parse_int_setting_wellFormedOrOutOfRange_returnsTheNumber(
        self, monkeypatch, text: str, expected: int
    ) -> None:
        # GIVEN a whole number, padded by an env file or negative (the grammar
        # is not a range check -- that is the server's job),
        # WHEN the knob is read,
        # THEN the number comes back as written:
        _set(monkeypatch, text)
        assert parse_int_setting(ENV, default="7500") == expected

    @pytest.mark.parametrize("text", ["abc", "1.5", "7 5 0 0", "", "  ", "0x10"])
    def test_parse_int_setting_notAWholeNumber_rejectsNamingTheEnvVar(
        self, monkeypatch, text: str
    ) -> None:
        # GIVEN text that is not a whole number -- including the empty value an
        # env file leaves behind, which the hand-rolled parsers read as a crash
        # or a default depending on the server,
        # WHEN the knob is read,
        # THEN it refuses, and the message is the shared wording:
        _set(monkeypatch, text)
        with pytest.raises(ValueError) as excinfo:
            parse_int_setting(ENV, default="7500")
        assert str(excinfo.value) == f"{ENV} must be a whole number, got {text!r}"

    def test_parse_int_setting_unset_usesTheDocumentedDefault(self, monkeypatch) -> None:
        # GIVEN the variable is not in the environment at all,
        # WHEN the knob is read,
        # THEN the textual default the call site states is what is parsed:
        _set(monkeypatch, None)
        assert parse_int_setting(ENV, default="7500") == 7500

    def test_parse_int_setting_brokenDefaultAtTheCallSite_failsLoudlyNotSilently(
        self, monkeypatch
    ) -> None:
        # GIVEN a server whose *own* default is not a number (a bug in the
        # server, only reachable when the operator leaves the variable unset),
        # WHEN the knob is read,
        # THEN it still raises rather than inventing a value:
        _set(monkeypatch, None)
        with pytest.raises(ValueError) as excinfo:
            parse_int_setting(ENV, default="seventy-five hundred")
        assert str(excinfo.value) == f"{ENV} must be a whole number, got 'seventy-five hundred'"

    def test_parse_int_setting_note_isAppendedToTheMessage(self, monkeypatch) -> None:
        # GIVEN a server that knows why its engine wants the knob,
        # WHEN the value is junk,
        # THEN the reason rides along, the way parse_device's note does:
        _set(monkeypatch, "abc")
        with pytest.raises(ValueError) as excinfo:
            parse_int_setting(ENV, default="7500", note="the engine binds one port")
        assert str(excinfo.value).endswith(
            "got 'abc' (the engine binds one port)"
        )


class TestParseFloatSetting:
    @pytest.mark.parametrize(
        "text,expected",
        [("1.1", 1.1), (" 1.25 ", 1.25), ("1", 1.0), ("-0.5", -0.5)],
    )
    def test_parse_float_setting_wellFormed_returnsTheNumber(
        self, monkeypatch, text: str, expected: float
    ) -> None:
        # GIVEN text a float() accepts,
        # WHEN the knob is read,
        # THEN the value comes back as a float (never a string left through):
        _set(monkeypatch, text)
        value = parse_float_setting(ENV, default="1.1")
        assert isinstance(value, float)
        assert value == pytest.approx(expected)

    @pytest.mark.parametrize("text", ["high", "1.2.3", "one", ""])
    def test_parse_float_setting_notANumber_rejectsNamingTheEnvVar(
        self, monkeypatch, text: str
    ) -> None:
        # GIVEN text that is not a number -- the case a Copilot review found on
        # VELVET_VOICE_FLOW_GAIN, where float() reported only the value,
        # WHEN the knob is read,
        # THEN the message names the variable instead:
        _set(monkeypatch, text)
        with pytest.raises(ValueError) as excinfo:
            parse_float_setting(ENV, default="1.1")
        assert str(excinfo.value) == f"{ENV} must be a number, got {text!r}"

    @pytest.mark.parametrize("text", ["inf", "-inf", "nan"])
    def test_parse_float_setting_nonFinite_passesTheGrammarForTheServerToJudge(
        self, monkeypatch, text: str
    ) -> None:
        # GIVEN a spelled-out non-finite value, which really is a number as far
        # as the grammar is concerned,
        # WHEN the knob is read,
        # THEN it parses: "finite and positive" is the owning server's rule and
        # is checked there (server_velvetVoice._validate_config), so the same
        # opinion must not live in two places:
        _set(monkeypatch, text)
        value = parse_float_setting(ENV, default="1.1")
        assert not math.isfinite(value)


class TestParseBoolSetting:
    @pytest.mark.parametrize(
        "text",
        [spelling for spelling in TRUE_SPELLINGS]
        + ["ON", "Yes", " TRUE ", "1 "],
    )
    def test_parse_bool_setting_trueSpellings_allReadAsTrue(
        self, monkeypatch, text: str
    ) -> None:
        # GIVEN any accepted spelling, in any case and padding,
        # WHEN the knob is read,
        # THEN it is on:
        _set(monkeypatch, text)
        assert parse_bool_setting(ENV, default="0") is True

    @pytest.mark.parametrize(
        "text",
        [spelling for spelling in FALSE_SPELLINGS] + ["OFF", "No", " FALSE "],
    )
    def test_parse_bool_setting_falseSpellings_allReadAsFalse(
        self, monkeypatch, text: str
    ) -> None:
        # GIVEN any accepted negative spelling,
        # WHEN the knob is read,
        # THEN it is off:
        _set(monkeypatch, text)
        assert parse_bool_setting(ENV, default="1") is False

    @pytest.mark.parametrize("text", ["ture", "enabled", "2", "maybe", "", "  ", "yess"])
    def test_parse_bool_setting_unrecognised_refusesRatherThanReadingAsOff(
        self, monkeypatch, text: str
    ) -> None:
        # GIVEN text outside the vocabulary -- the four parsers this replaced all
        # answered "off" to these, so a typo disabled a feature nobody chose to
        # disable,
        # WHEN the knob is read,
        # THEN the process refuses to start, with the vocabulary in the message:
        _set(monkeypatch, text)
        with pytest.raises(ValueError) as excinfo:
            parse_bool_setting(ENV, default="1")
        message = str(excinfo.value)
        assert message.startswith(f"{ENV} must be one of ")
        assert repr(text) in message

    def test_parse_bool_setting_unset_usesTheDocumentedDefault(self, monkeypatch) -> None:
        # GIVEN the variable is absent,
        # WHEN the knob is read,
        # THEN the default the call site documents decides it -- an absent flag
        # is not the same thing as a broken one:
        _set(monkeypatch, None)
        assert parse_bool_setting(ENV, default="0") is False
        assert parse_bool_setting(ENV, default="1") is True

    def test_parse_bool_setting_vocabulary_isOneDisjointList(self) -> None:
        # GIVEN the shared vocabulary,
        # THEN no spelling means both things and the advertised list is exactly
        # the accepted one:
        assert not set(TRUE_SPELLINGS) & set(FALSE_SPELLINGS)
        assert set(BOOL_SPELLINGS) == set(TRUE_SPELLINGS) | set(FALSE_SPELLINGS)
        assert len(BOOL_SPELLINGS) == len(TRUE_SPELLINGS) + len(FALSE_SPELLINGS)
