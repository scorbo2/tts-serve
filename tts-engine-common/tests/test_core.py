"""Tests for the small dependency-free helpers in tts_engine_common.core."""

from __future__ import annotations

import uuid

import pytest

from tts_engine_common.core import (
    MAX_AUDIO_B64_CHARS,
    RELEASE_VERSION,
    SCHEMA_VERSION,
    compute_rtf,
    decode_base64,
    new_request_id,
    pcm_seconds_for_b64_chars,
)


class TestDecodeBase64:
    def test_decode_base64_validInput_returnsRawBytes(self) -> None:
        # GIVEN a valid base64 string:
        payload = "aGVsbG8="  # "hello"

        # WHEN decoded strictly:
        raw = decode_base64(payload)

        # THEN we get the original bytes back:
        assert raw == b"hello"

    def test_decode_base64_nonAlphabetCharacter_raisesValueError(self) -> None:
        # GIVEN base64 with an invalid character (! is not in the alphabet):
        payload = "aGVsbG8!"

        # WHEN decoded with validate=True,
        # THEN it raises ValueError (so the server can 422 instead of guessing):
        with pytest.raises(ValueError):
            decode_base64(payload)

    def test_decode_base64_badPadding_raisesValueError(self) -> None:
        # GIVEN base64 whose length is not a multiple of 4:
        payload = "aGVsbG"

        # WHEN decoded strictly:
        with pytest.raises(ValueError):
            decode_base64(payload)


class TestComputeRtf:
    def test_compute_rtf_twoSecondsForOneSecondAudio_returnsTwo(self) -> None:
        # GIVEN 1 second of 24 kHz audio (24000 samples) generated in 2 s:
        rtf = compute_rtf(time_used_s=2.0, num_samples=24000, sample_rate=24000)

        # THEN the real-time factor is 2.0:
        assert rtf == pytest.approx(2.0)

    def test_compute_rtf_fasterThanRealtime_returnsFraction(self) -> None:
        # GIVEN 1 second of audio generated in 0.5 s:
        rtf = compute_rtf(time_used_s=0.5, num_samples=24000, sample_rate=24000)

        # THEN the factor is 0.5:
        assert rtf == pytest.approx(0.5)

    def test_compute_rtf_zeroSamples_returnsNone(self) -> None:
        # GIVEN no audio at all:
        rtf = compute_rtf(time_used_s=1.0, num_samples=0, sample_rate=24000)

        # THEN the factor is uncomputable:
        assert rtf is None

    def test_compute_rtf_zeroSampleRate_returnsNone(self) -> None:
        # GIVEN a nonsensical sample rate:
        rtf = compute_rtf(time_used_s=1.0, num_samples=24000, sample_rate=0)

        # THEN the factor is uncomputable:
        assert rtf is None

    def test_compute_rtf_negativeSampleRate_returnsNone(self) -> None:
        # GIVEN a negative sample rate:
        rtf = compute_rtf(time_used_s=1.0, num_samples=24000, sample_rate=-8000)

        # THEN the factor is uncomputable:
        assert rtf is None


class TestReleaseVersion:
    def test_releaseVersion_matchesGitTagForm(self) -> None:
        # GIVEN the single release-version constant (git tags carry no 'v'
        # prefix: "1.4", not "v1.4"):
        # WHEN split into dotted segments,
        # THEN every segment is numeric and there are at least two:
        segments = RELEASE_VERSION.split(".")
        assert len(segments) >= 2
        assert all(segment.isdigit() for segment in segments)

    def test_releaseVersion_isDistinctFromPackageVersion(self) -> None:
        # GIVEN the tts-serve release line and the tts-engine-common package
        # version — two independent numbers (the shared package is versioned
        # on its own schedule and historically stays at 0.1.0):
        import tts_engine_common

        # WHEN compared,
        # THEN they are different constants and the package version is
        # never used as the release line by accident:
        assert RELEASE_VERSION != tts_engine_common.__version__

    def test_releaseVersion_isNotTheSchemaVersion(self) -> None:
        # GIVEN the release line (str, bumped every release) and the
        # capabilities contract version (int, bumped only on breaking
        # changes) — a client gates on SCHEMA_VERSION, never on the
        # release line:
        # WHEN compared,
        # THEN they are different types and never conflated:
        assert isinstance(RELEASE_VERSION, str)
        assert isinstance(SCHEMA_VERSION, int)

    def test_releaseVersion_isExportedFromPackageRoot(self) -> None:
        # GIVEN the package root's public API:
        import tts_engine_common

        # WHEN inspected,
        # THEN RELEASE_VERSION is importable from the root and listed in
        # __all__, so servers never reach into submodules for it:
        assert tts_engine_common.RELEASE_VERSION == RELEASE_VERSION
        assert "RELEASE_VERSION" in tts_engine_common.__all__


class TestMaxAudioB64Chars:
    # The payload valve every server borrows instead of re-typing (issue #84
    # was fifteen hand-typed comments about fifteen hand-typed literals).

    def test_maxAudioB64Chars_isAPositiveCharacterCount(self) -> None:
        # GIVEN the shared cap,
        # WHEN inspected,
        # THEN it is a plain positive int: a cap this test cannot multiply is
        # a cap no comment can be checked against:
        assert isinstance(MAX_AUDIO_B64_CHARS, int)
        assert not isinstance(MAX_AUDIO_B64_CHARS, bool)
        assert MAX_AUDIO_B64_CHARS > 0

    def test_maxAudioB64Chars_describesContainerBytesNotCharacters(self) -> None:
        # GIVEN the cap's own unit contract (characters of base64, not bytes),
        # WHEN converted to seconds at 24 kHz,
        # THEN it lands on the ~156 s the servers' comments now state -- so a
        # change to the constant makes fifteen documented sentences wrong at
        # once, which is the point of measuring it here:
        assert pcm_seconds_for_b64_chars(MAX_AUDIO_B64_CHARS, 24000) == pytest.approx(156.25)

    def test_maxAudioB64Chars_isExportedFromPackageRoot(self) -> None:
        # GIVEN the package root's public API (same rule as RELEASE_VERSION):
        import tts_engine_common

        # WHEN inspected,
        # THEN servers import the valve from the root instead of keeping a
        # private copy of the number:
        assert tts_engine_common.MAX_AUDIO_B64_CHARS == MAX_AUDIO_B64_CHARS
        assert "MAX_AUDIO_B64_CHARS" in tts_engine_common.__all__


class TestPcmSecondsForB64Chars:
    # The arithmetic behind every "~156 s of 24 kHz audio" comment in impl/
    # (issue #84: ten of fifteen of those sentences were wrong).

    CAP = 10_000_000

    def test_pcmSecondsForB64Chars_fleetCapAt24kHz_is156Seconds(self) -> None:
        # GIVEN the cap every tts-serve server puts on audio_base64:
        # WHEN converted at 24 kHz 16-bit mono (48 kB/s),
        # THEN it is ~156 s, not the "~5 min" eight servers used to claim:
        assert pcm_seconds_for_b64_chars(self.CAP, 24000) == pytest.approx(156.25)

    def test_pcmSecondsForB64Chars_fleetCapAtEachAdvertisedRate_matchesBytes(self) -> None:
        # GIVEN the four output rates the fleet ships,
        # WHEN each is converted,
        # THEN the result is exactly the decoded bytes divided by that rate's
        # bytes-per-second -- the invariant a rounded comment is allowed to
        # approximate but never contradict:
        for rate in (22050, 24000, 44100, 48000):
            expected = self.CAP * 3 / 4 / (rate * 2)
            assert pcm_seconds_for_b64_chars(self.CAP, rate) == pytest.approx(expected)

    def test_pcmSecondsForB64Chars_higherSampleRate_isShorterDuration(self) -> None:
        # GIVEN the same number of characters,
        # WHEN read at 48 kHz instead of 24 kHz,
        # THEN the duration halves: the byte budget is fixed, the rate is not:
        assert pcm_seconds_for_b64_chars(self.CAP, 48000) == pytest.approx(
            pcm_seconds_for_b64_chars(self.CAP, 24000) / 2
        )

    def test_pcmSecondsForB64Chars_stereoOr24Bit_isShorterDuration(self) -> None:
        # GIVEN a wider sample format (stereo, or 3 bytes per sample),
        # WHEN converted,
        # THEN it costs proportionally more bytes per second, so less of the
        # payload budget is audio (the fleet's WAVs are mono PCM_16; these
        # arguments exist so a helper is not re-derived for the exception):
        assert pcm_seconds_for_b64_chars(self.CAP, 24000, channels=2) == pytest.approx(
            pcm_seconds_for_b64_chars(self.CAP, 24000) / 2
        )
        assert pcm_seconds_for_b64_chars(
            self.CAP, 24000, bytes_per_sample=3
        ) == pytest.approx(pcm_seconds_for_b64_chars(self.CAP, 24000) / 1.5)

    def test_pcmSecondsForB64Chars_zeroCap_returnsZeroSeconds(self) -> None:
        # GIVEN a cap of nothing at all,
        # WHEN converted,
        # THEN it holds no audio (and does not divide by anything):
        assert pcm_seconds_for_b64_chars(0, 24000) == 0.0

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"b64_chars": -1, "sample_rate": 24000},
            {"b64_chars": 100, "sample_rate": 0},
            {"b64_chars": 100, "sample_rate": -24000},
            {"b64_chars": 100, "sample_rate": 24000, "channels": 0},
            {"b64_chars": 100, "sample_rate": 24000, "bytes_per_sample": 0},
        ],
    )
    def test_pcmSecondsForB64Chars_nonPositiveGeometry_raisesValueError(self, kwargs) -> None:
        # GIVEN inputs that would silently produce zero, infinity or a
        # negative duration,
        # WHEN converted,
        # THEN they are refused rather than reported (a comment computed from
        # a nonsense figure is how this whole mess started):
        with pytest.raises(ValueError):
            pcm_seconds_for_b64_chars(**kwargs)

    def test_pcmSecondsForB64Chars_isExportedFromPackageRoot(self) -> None:
        # GIVEN the package root's public API (same rule as RELEASE_VERSION):
        import tts_engine_common

        # WHEN inspected,
        # THEN servers and contract tests can import it from the root:
        assert tts_engine_common.pcm_seconds_for_b64_chars is pcm_seconds_for_b64_chars
        assert "pcm_seconds_for_b64_chars" in tts_engine_common.__all__


class TestNewRequestId:
    def test_newRequestId_returnsUuid4String(self) -> None:
        # GIVEN the request-id minter every server now uses,
        # WHEN an id is minted,
        # THEN it is a UUID v4 string -- what a client sees in the response's
        # `fid` and what a log grep has to match verbatim:
        value = new_request_id()
        assert isinstance(value, str)
        assert uuid.UUID(value).version == 4

    def test_newRequestId_repeatedCalls_returnDistinctIds(self) -> None:
        # GIVEN four clients hitting one server at once (issue #82 is the
        # concurrency report that made the id worth having),
        # WHEN each request mints its own id,
        # THEN no two collide, so a log line belongs to exactly one request:
        ids = [new_request_id() for _ in range(64)]
        assert len(set(ids)) == len(ids)

    def test_newRequestId_isExportedFromPackageRoot(self) -> None:
        # GIVEN the package root's public API (same rule as RELEASE_VERSION):
        import tts_engine_common

        # WHEN inspected,
        # THEN servers import the minter from the root rather than reaching
        # into tts_engine_common.core -- and never pasting uuid4 inline:
        assert tts_engine_common.new_request_id is new_request_id
        assert "new_request_id" in tts_engine_common.__all__
