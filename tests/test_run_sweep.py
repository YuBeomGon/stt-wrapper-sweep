"""Step 5 DoD: --n-trials 3 completes, study.db has trials + user_attrs (GPU-free).

Engine + CER service are injected as fakes so this runs without a GPU or the
evaluating-cer service.
"""

from __future__ import annotations

import wave
from pathlib import Path

import optuna

from sweep.build_manifest import write_manifest
from sweep.cer_client import SampleCer
from sweep.config import load_config
from sweep.run_sweep import run_stage
from sweep.transcribe import ChannelHyp

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _write_wav(path: Path, seconds=1.0, sr=16000):
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(seconds * sr)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * n)


def _setup(tmp_path, monkeypatch):
    wav_root = tmp_path / "wav"
    ref_root = tmp_path / "ref"
    monkeypatch.setenv("WAV_ROOT", str(wav_root))
    monkeypatch.setenv("REF_ROOT", str(ref_root))
    monkeypatch.setenv("MANIFEST_PATH", str(tmp_path / "manifest.tsv"))
    monkeypatch.setenv("STUDY_DB", str(tmp_path / "study.db"))
    monkeypatch.setenv("MANIFEST_DATES", "20250704")

    date_ref = ref_root / "AIG_녹취반출_20250704"
    date_wav = wav_root / "AIG_녹취반출_20250704"
    date_ref.mkdir(parents=True, exist_ok=True)
    for stem in ("s1", "s2"):
        (date_ref / f"{stem}_l.txt").write_text("정답 텍스트입니다", encoding="utf-8")
        _write_wav(date_wav / f"{stem}_l.wav")

    cfg = load_config()
    write_manifest(cfg)
    return cfg


class _FakeEngine:
    pass


def _fake_transcribe(engine, wav_path, date, channel, opts, *, stem=None):
    # text varies with beam_size so different trials get different CER
    return ChannelHyp(
        stem=stem or "s", date=date, channel=channel,
        text="정답 텍스트입니다" if opts.beam_size >= 5 else "틀린 텍스트",
        segments=[], rtf=0.5, audio_sec=10.0,
    )


def _fake_score(pairs, cfg=None):
    out = []
    for ref, hyp, sid in pairs:
        cer = 0.0 if ref.replace(" ", "") == hyp.replace(" ", "") else 0.5
        out.append(SampleCer(sid, sid.split("__", 1)[0], cer, len(ref.replace(" ", ""))))
    return out


def test_stage_a_smoke_three_trials(tmp_path, monkeypatch):
    cfg = _setup(tmp_path, monkeypatch)

    report = run_stage(
        "A", n_trials=3, cfg=cfg,
        engine=_FakeEngine(),
        transcribe_fn=_fake_transcribe,
        score_fn=_fake_score,
        warm_start=True,
    )

    assert report.n_trials >= 3
    assert report.stage == "A"

    # reload study from sqlite storage and check user_attrs were logged
    study = optuna.load_study(study_name="stt_sweep_stage_A", storage=cfg.study_storage())
    assert len(study.trials) >= 3
    completed = [t for t in study.trials
                 if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None]
    assert completed, "no completed trials"
    attrs = completed[0].user_attrs
    assert "cer_micro" in attrs
    assert "rtf_mean" in attrs
    assert "cer_20250704" in attrs
    assert attrs["scorecard"]["version"] == 1


def test_resume_from_storage(tmp_path, monkeypatch):
    cfg = _setup(tmp_path, monkeypatch)
    run_stage("A", 2, cfg=cfg, engine=_FakeEngine(),
              transcribe_fn=_fake_transcribe, score_fn=_fake_score)
    # second call resumes the same study (load_if_exists) and adds more
    run_stage("A", 2, cfg=cfg, engine=_FakeEngine(),
              transcribe_fn=_fake_transcribe, score_fn=_fake_score, warm_start=False)
    study = optuna.load_study(study_name="stt_sweep_stage_A", storage=cfg.study_storage())
    assert len(study.trials) >= 4


def test_trial_failure_is_recorded_and_sweep_continues(tmp_path, monkeypatch):
    cfg = _setup(tmp_path, monkeypatch)
    calls = {"n": 0}

    def flaky_transcribe(engine, wav_path, date, channel, opts, *, stem=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("bad trial combo")
        return _fake_transcribe(engine, wav_path, date, channel, opts, stem=stem)

    run_stage(
        "A", n_trials=2, cfg=cfg,
        engine=_FakeEngine(),
        transcribe_fn=flaky_transcribe,
        score_fn=_fake_score,
        warm_start=True,
        study_name="failure_continue",
        study_db=str(tmp_path / "failure_continue.db"),
    )

    study = optuna.load_study(
        study_name="failure_continue",
        storage=f"sqlite:///{tmp_path / 'failure_continue.db'}",
    )
    states = [t.state for t in study.trials]
    assert optuna.trial.TrialState.FAIL in states
    assert optuna.trial.TrialState.COMPLETE in states
