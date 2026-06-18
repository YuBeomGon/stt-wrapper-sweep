"""Step 2 DoD: transcribe_one smoke (engine mocked, GPU-free) + RTF / wav loading."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from sweep.transcribe import ChannelHyp, _resample_linear, load_wav, transcribe_one
from whisper_lm_fusion import DecodeOptions
from whisper_lm_fusion.results import Segment, TranscriptionResult


class _FakeEngine:
    """Returns a fixed transcription; records the options it was called with."""

    def __init__(self):
        self.last_options = None

    def transcribe(self, audio, sr, options):
        self.last_options = options
        return TranscriptionResult(
            text="안녕하세요 테스트",
            segments=[Segment(text="안녕하세요 테스트", start=0.0, end=1.0,
                              logprob=-0.3, no_speech_prob=0.01)],
        )


def _write_wav(path: Path, seconds: float = 2.0, sr: int = 16000):
    n = int(seconds * sr)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x01\x00" * n)


def test_load_wav_mono_float32(tmp_path):
    p = tmp_path / "x.wav"
    _write_wav(p, seconds=1.0, sr=16000)
    audio, sr = load_wav(str(p))
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert sr == 16000
    assert audio.shape[0] == 16000


def test_load_wav_resamples_to_16k(tmp_path):
    p = tmp_path / "y.wav"
    _write_wav(p, seconds=1.0, sr=8000)
    audio, sr = load_wav(str(p))
    assert sr == 16000
    assert abs(audio.shape[0] - 16000) <= 2


def test_resample_linear_length():
    x = np.linspace(0, 1, 8000, dtype=np.float32)
    out = _resample_linear(x, 8000, 16000)
    assert abs(len(out) - 16000) <= 2


def test_transcribe_one_forces_segments_and_rtf(tmp_path):
    p = tmp_path / "00001_l.wav"
    _write_wav(p, seconds=2.0, sr=16000)
    eng = _FakeEngine()

    hyp = transcribe_one(eng, str(p), "20250704", "l",
                         DecodeOptions(return_segments=False), stem="00001")

    assert isinstance(hyp, ChannelHyp)
    assert hyp.text == "안녕하세요 테스트"
    assert hyp.stem == "00001" and hyp.date == "20250704" and hyp.channel == "l"
    assert len(hyp.segments) == 1
    assert hyp.segments[0].no_speech_prob == pytest.approx(0.01)
    assert hyp.rtf > 0
    assert hyp.audio_sec == pytest.approx(2.0, abs=0.01)
    # return_segments must be forced True even though caller passed False
    assert eng.last_options.return_segments is True


def test_transcribe_one_infers_stem_from_filename(tmp_path):
    p = tmp_path / "abc123_r.wav"
    _write_wav(p, seconds=1.0)
    hyp = transcribe_one(_FakeEngine(), str(p), "20250715", "r", DecodeOptions())
    assert hyp.stem == "abc123"
