#!/usr/bin/env python
"""Step 0 verification: boot engine (fusion OFF) + 1-file l/r transcribe + align probe.

Prints, per channel: hyp text, per-segment no_speech_prob/logprob (first segment),
wall-clock RTF.  Then probes whether ``align_tail_trim`` changes the output (resolves
sweep_design.md §5.3 align gating).

Run with reference.md §1 env (override defaults via env vars as needed):

    export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libstdc++.so.6:\
/data/MyProject/stt/aig_mvp/CTranslate2/build-kenlm/libctranslate2.so.4.7.2"
    export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
    export MODEL_PATH=...   WAV_ROOT=...   DEVICE=cuda  COMPUTE_TYPE=float16
    python scripts/smoke_step0.py [stem]

Exits 0 on a clean transcribe; the operator eyeballs one hyp line + the align verdict.
"""

from __future__ import annotations

import glob
import os
import sys
import time
from pathlib import Path

# allow running from repo root without install
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sweep.config import load_config  # noqa: E402
from sweep.transcribe import load_wav  # noqa: E402


def _pick_stem(wav_root: str, stem: str | None) -> str:
    if stem:
        return stem
    l_wavs = sorted(glob.glob(os.path.join(wav_root, "*_l.wav")))
    r_stems = {os.path.basename(p)[:-6] for p in glob.glob(os.path.join(wav_root, "*_r.wav"))}
    for p in l_wavs:
        base = os.path.basename(p)[:-6]
        if base in r_stems:
            return base
    if l_wavs:
        return os.path.basename(l_wavs[0])[:-6]
    raise SystemExit(f"no *_l.wav found under {wav_root}")


def main() -> int:
    cfg = load_config()
    stem = _pick_stem(cfg.wav_root, sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"model={cfg.model_path}")
    print(f"device={cfg.device} compute_type={cfg.compute_type}")
    print(f"stem={stem}")

    import whisper_lm_fusion as wlf
    from whisper_lm_fusion import DecodeOptions

    t0 = time.perf_counter()
    engine = wlf.load(
        cfg.model_path, lm_path=None, backend="ct2",
        device=cfg.device, compute_type=cfg.compute_type,
    )
    print(f"boot OK in {time.perf_counter() - t0:.1f}s (fusion OFF)")

    align_off_text = None
    for channel in ("l", "r"):
        wav = os.path.join(cfg.wav_root, f"{stem}_{channel}.wav")
        if not os.path.isfile(wav):
            print(f"[{channel}] (skip — {wav} missing)")
            continue
        audio, sr = load_wav(wav)
        audio_sec = len(audio) / sr if sr else 0.0
        t = time.perf_counter()
        res = engine.transcribe(audio, sr, DecodeOptions(return_segments=True))
        rtf = (time.perf_counter() - t) / audio_sec if audio_sec else 0.0
        seg0 = res.segments[0] if res.segments else None
        print(f"[{channel}] rtf={rtf:.3f} audio_sec={audio_sec:.1f} "
              f"n_segments={len(res.segments or [])}")
        print(f"[{channel}] hyp: {res.text[:120]!r}")
        if seg0 is not None:
            print(f"[{channel}] seg0 no_speech_prob={seg0.no_speech_prob:.3f} "
                  f"logprob={seg0.logprob:.3f}")
        if channel == "l":
            align_off_text = res.text

    # align probe (force trigger via logprob_threshold=0.0)
    wav_l = os.path.join(cfg.wav_root, f"{stem}_l.wav")
    if os.path.isfile(wav_l) and align_off_text is not None:
        audio, sr = load_wav(wav_l)
        on = engine.transcribe(
            audio, sr,
            DecodeOptions(return_segments=True, align_tail_trim=True, logprob_threshold=0.0),
        ).text
        changed = on != align_off_text
        has_align = hasattr(getattr(engine._backend, "_model", None), "align")
        print(f"ALIGN: model.align_attr={has_align} output_changed={changed} "
              f"-> align_supported={'YES' if changed else 'NO (no-op)'}")

    print("smoke_step0 OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
