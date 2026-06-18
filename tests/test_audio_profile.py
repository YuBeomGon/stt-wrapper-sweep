"""Audio profiler tests — real generated wav (GPU-free, no model)."""

from __future__ import annotations

import numpy as np
import soundfile as sf

from sweep import audio_profile as ap


def _write_wav(path, *, sr=16000):
    # 1s tone, 1s silence, 2s tone -> speech_ratio ~0.75, longest run ~2s
    t = np.linspace(0, 1, sr, endpoint=False)
    tone = 0.5 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    sig = np.concatenate([tone, np.zeros(sr, np.float32), tone, tone])
    sf.write(path, sig, sr)
    return path


def test_profile_audio_features(tmp_path):
    wav = _write_wav(tmp_path / "a.wav")
    p = ap.profile_audio(str(wav))
    assert p["available"] is True
    assert 3.9 < p["duration_s"] < 4.1
    assert 0.6 < p["speech_ratio"] < 0.9          # ~3s of 4s voiced
    assert 1.8 < p["longest_voiced_run_s"] < 2.3  # the trailing 2s tone block


def test_profile_missing_file_is_best_effort(tmp_path):
    p = ap.profile_audio(str(tmp_path / "nope.wav"))
    assert p == {"available": False}


def test_build_profile_adds_speech_rate(tmp_path):
    wav = _write_wav(tmp_path / "a.wav")
    out = ap.build_profile([("s1", str(wav), 300)])  # 300 ref chars
    p = out["s1"]
    assert p["available"] and p["ref_chars"] == 300
    assert p["speech_rate"] > 0  # chars / speech-seconds


def test_load_or_build_caches_and_reuses(tmp_path):
    wav = _write_wav(tmp_path / "a.wav")
    cache = tmp_path / "audio_profile.json"
    items = [("s1", str(wav), 300)]
    first = ap.load_or_build(items, cache)
    assert cache.exists() and "s1" in first
    second = ap.load_or_build(items, cache)
    assert second["s1"]["available"] is True

    # If the wav changes or disappears, the signature must invalidate the cache.
    wav.unlink()
    third = ap.load_or_build(items, cache)
    assert third["s1"]["available"] is False


def test_audio_profile_env_disables(tmp_path, monkeypatch):
    wav = _write_wav(tmp_path / "a.wav")
    monkeypatch.setenv("AUDIO_PROFILE", "0")
    assert ap.load_or_build([("s1", str(wav), 300)], tmp_path / "c.json") == {}
