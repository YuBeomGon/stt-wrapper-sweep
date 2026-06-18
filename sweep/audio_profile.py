"""Decode-independent audio profiling for the eval-of-record.

The audio itself never changes across decoder configs, so per-file acoustic features
(duration, speech/pause ratio, longest no-pause run, speech rate) are computed ONCE and
cached, then reused by every run to localize difficulty (fast speech, dense "약관"
reading) without reading transcripts.

Features are deliberately simple and deterministic (energy-gate VAD via a cumsum-of-
squares RMS, thresholded a fixed dB below the file's loudest frame). Precision is not
critical — what matters is a stable RELATIVE ranking of files across the dataset.

Speech rate needs a char count, which comes from the (also decode-independent) reference,
so it is filled in by :func:`build_profile` where refs are available, not in
:func:`profile_audio`.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("sweep.audio_profile")

# energy-gate VAD params
_FRAME_MS = 30.0
_HOP_MS = 10.0
_DB_DROP = 30.0  # frames quieter than (peak_dB - DB_DROP) are treated as non-speech
_CACHE_SIGNATURE_VERSION = 2


def profile_audio(wav_path: str) -> dict[str, Any]:
    """Pure acoustic features for one file. Best-effort: unreadable -> available=False."""
    try:
        import soundfile as sf

        audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    except Exception as e:  # noqa: BLE001 — missing/corrupt wav must not break the eval
        log.warning("audio profile skipped for %s: %s", wav_path, e)
        return {"available": False}

    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    n = int(audio.shape[0]) if audio.size else 0
    duration = (n / sr) if sr else 0.0
    if n == 0 or not sr:
        return {"available": True, "duration_s": duration, "speech_ratio": 0.0,
                "pause_ratio": 1.0, "longest_voiced_run_s": 0.0, "voiced_run_count": 0}

    frame = max(1, int(sr * _FRAME_MS / 1000.0))
    hop = max(1, int(sr * _HOP_MS / 1000.0))
    hop_s = hop / sr
    if n < frame:
        return {"available": True, "duration_s": duration, "speech_ratio": 1.0,
                "pause_ratio": 0.0, "longest_voiced_run_s": duration, "voiced_run_count": 1}

    # O(n) framewise RMS via cumulative sum of squares
    sq = np.cumsum(np.concatenate([[0.0], audio.astype(np.float64) ** 2]))
    starts = np.arange(0, n - frame + 1, hop)
    rms = np.sqrt((sq[starts + frame] - sq[starts]) / frame + 1e-12)
    db = 20.0 * np.log10(rms + 1e-12)
    voiced = db > (float(db.max()) - _DB_DROP)

    speech_ratio = float(voiced.mean())
    # longest consecutive voiced run + run count (transitions into voiced)
    longest = cur = runs = 0
    prev = False
    for v in voiced.tolist():
        if v:
            cur += 1
            if not prev:
                runs += 1
            longest = max(longest, cur)
        else:
            cur = 0
        prev = v

    return {
        "available": True,
        "duration_s": round(duration, 3),
        "speech_ratio": round(speech_ratio, 4),
        "pause_ratio": round(1.0 - speech_ratio, 4),
        "longest_voiced_run_s": round(longest * hop_s, 3),
        "voiced_run_count": runs,
    }


def build_profile(items: list[tuple[str, str, int]]) -> dict[str, dict[str, Any]]:
    """Profile every file. ``items`` = list of (sample_id, wav_path, ref_chars).

    Adds ``speech_rate`` (ref chars per estimated speech-second) where measurable.
    """
    out: dict[str, dict[str, Any]] = {}
    for sample_id, wav_path, ref_chars in items:
        p = profile_audio(wav_path)
        if p.get("available"):
            speech_s = p["speech_ratio"] * p["duration_s"]
            p["ref_chars"] = int(ref_chars)
            p["speech_rate"] = round(ref_chars / speech_s, 3) if speech_s > 0.05 else 0.0
        out[sample_id] = p
    return out


def _wav_fingerprint(wav_path: str) -> dict[str, Any]:
    """Stable cache identity for a wav path without hashing large audio files."""
    path = Path(wav_path).expanduser()
    try:
        normalized = str(path.resolve(strict=False))
    except OSError:
        normalized = str(path)
    try:
        st = path.stat()
    except OSError:
        return {"wav_path": normalized, "exists": False}
    return {
        "wav_path": normalized,
        "exists": True,
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
    }


def _signature(items: list[tuple[str, str, int]]) -> dict[str, Any]:
    """Cache key for the actual dataset files, not just logical sample ids."""
    files: list[dict[str, Any]] = []
    for sample_id, wav_path, ref_chars in items:
        files.append({
            "sample_id": sample_id,
            "ref_chars": int(ref_chars),
            **_wav_fingerprint(wav_path),
        })
    return {
        "version": _CACHE_SIGNATURE_VERSION,
        "n": len(items),
        "files": sorted(files, key=lambda p: p["sample_id"]),
    }


def load_or_build(items: list[tuple[str, str, int]], cache_path: Path) -> dict[str, dict[str, Any]]:
    """Return cached profiles if the dataset signature matches, else (re)build and cache.

    The cache is dataset-level (shared across experiment campaigns); set ``AUDIO_PROFILE=0``
    to disable profiling entirely (returns {}).
    """
    if os.environ.get("AUDIO_PROFILE", "1") in ("0", "false", "False"):
        return {}
    sig = _signature(items)
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("signature") == sig:
                return cached.get("profiles", {})
        except Exception:  # noqa: BLE001 — corrupt cache -> rebuild
            pass
    profiles = build_profile(items)
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({"signature": sig, "profiles": profiles}, ensure_ascii=False, indent=2),
            encoding="utf-8")
    except Exception as e:  # noqa: BLE001 — caching is best-effort
        log.warning("could not write audio profile cache %s: %s", cache_path, e)
    return profiles
