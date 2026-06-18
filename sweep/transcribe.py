"""Transcription: ``DecodeOptions`` -> per-channel hypothesis + wall-clock RTF.

The engine exposes no RTF field, so RTF is measured as ``elapsed_sec / audio_sec``
(implementation_plan.md §0.3).  ``return_segments=True`` is forced so the objective
can read per-segment ``no_speech_prob`` / ``logprob`` signals.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import soundfile as sf

if TYPE_CHECKING:
    from whisper_lm_fusion import DecodeOptions, Engine

TARGET_SR = 16000


@dataclass
class ChannelHyp:
    """One channel's hypothesis for one stem."""

    stem: str
    date: str
    channel: str  # "l" | "r"
    text: str
    segments: list[Any]  # list[Segment]; no_speech_prob/logprob included
    rtf: float
    audio_sec: float


def load_wav(path: str) -> tuple[np.ndarray, int]:
    """Load ``path`` as mono float32, resampled to 16 kHz if needed."""
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:  # collapse stereo to mono
        audio = audio.mean(axis=1)
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sr != TARGET_SR and audio.size:
        audio = _resample_linear(audio, sr, TARGET_SR)
        sr = TARGET_SR
    return audio, sr


def _resample_linear(audio: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    """Cheap linear resample (avoids a scipy/resampy dependency)."""
    if sr == target_sr or audio.size == 0:
        return audio
    duration = audio.shape[0] / sr
    n_target = int(round(duration * target_sr))
    if n_target <= 0:
        return audio.astype(np.float32)
    src_x = np.linspace(0.0, duration, num=audio.shape[0], endpoint=False)
    dst_x = np.linspace(0.0, duration, num=n_target, endpoint=False)
    return np.interp(dst_x, src_x, audio).astype(np.float32)


def _force_segments(opts: "DecodeOptions") -> "DecodeOptions":
    if getattr(opts, "return_segments", False):
        return opts
    return replace(opts, return_segments=True)


def transcribe_one(
    engine: "Engine",
    wav_path: str,
    date: str,
    channel: str,
    opts: "DecodeOptions",
    *,
    stem: str | None = None,
) -> ChannelHyp:
    """Transcribe one channel WAV and return a :class:`ChannelHyp` with RTF."""
    audio, sr = load_wav(wav_path)
    audio_sec = float(audio.shape[0]) / sr if sr else 0.0
    opts = _force_segments(opts)

    start = time.perf_counter()
    result = engine.transcribe(audio, sr, opts)
    elapsed = time.perf_counter() - start

    rtf = elapsed / audio_sec if audio_sec > 0 else 0.0
    if stem is None:
        import os

        stem = os.path.basename(wav_path)
        for suffix in (f"_{channel}.wav", ".wav"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break

    return ChannelHyp(
        stem=stem,
        date=date,
        channel=channel,
        text=result.text or "",
        segments=list(result.segments or []),
        rtf=rtf,
        audio_sec=audio_sec,
    )
