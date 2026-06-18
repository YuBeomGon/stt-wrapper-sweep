"""Step 3 DoD: micro-CER formula + per-date + guardrails (CER service mocked)."""

from __future__ import annotations

import math


from sweep.cer_client import SampleCer
from sweep.config import load_config
from sweep.objective import aggregate, micro_cer
from sweep.transcribe import ChannelHyp


def _hyp(stem, date, channel, text, rtf=0.5, audio_sec=10.0):
    return ChannelHyp(
        stem=stem, date=date, channel=channel, text=text,
        segments=[], rtf=rtf, audio_sec=audio_sec,
    )


def test_micro_cer_is_char_weighted_not_simple_mean():
    # sample 1: cer=0.5 over 100 chars; sample 2: cer=0.0 over 900 chars.
    # simple mean = 0.25 ; char-weighted micro = (0.5*100 + 0*900)/1000 = 0.05
    samples = [
        SampleCer("a", "20250704", 0.5, 100),
        SampleCer("b", "20250704", 0.0, 900),
    ]
    assert math.isclose(micro_cer(samples), 0.05, rel_tol=1e-9)
    assert not math.isclose(micro_cer(samples), 0.25)


def test_zero_ref_len_samples_excluded():
    samples = [
        SampleCer("a", "20250704", 1.0, 0),   # excluded
        SampleCer("b", "20250704", 0.2, 50),
    ]
    assert math.isclose(micro_cer(samples), 0.2, rel_tol=1e-9)


def test_per_date_aggregation():
    samples = [
        SampleCer("a", "20250704", 0.1, 100),
        SampleCer("b", "20250715", 0.4, 100),
        SampleCer("c", "20250715", 0.0, 100),
    ]
    hyps = [
        _hyp("a", "20250704", "l", "x"),
        _hyp("b", "20250715", "l", "y"),
        _hyp("c", "20250715", "r", "z"),
    ]
    res = aggregate(samples, hyps)
    assert set(res.cer_by_date) == {"20250704", "20250715"}
    assert math.isclose(res.cer_by_date["20250704"], 0.1, rel_tol=1e-9)
    assert math.isclose(res.cer_by_date["20250715"], 0.2, rel_tol=1e-9)  # (0.4+0.0)/2 weighted
    assert math.isclose(res.cer_micro, (0.1 * 100 + 0.4 * 100 + 0.0 * 100) / 300, rel_tol=1e-9)


def test_rtf_is_audio_weighted():
    samples = [SampleCer("a", "20250704", 0.0, 100), SampleCer("b", "20250704", 0.0, 100)]
    hyps = [
        _hyp("a", "20250704", "l", "", rtf=1.0, audio_sec=90.0),
        _hyp("b", "20250704", "r", "", rtf=0.1, audio_sec=10.0),
    ]
    res = aggregate(samples, hyps)
    # (1.0*90 + 0.1*10)/100 = 0.91
    assert math.isclose(res.rtf_mean, 0.91, rel_tol=1e-9)


def test_hallucination_exceedance_sets_flag_note(monkeypatch):
    # advisory only: exceeding hallu_max sets flag_note for tie-break/logging,
    # it does NOT prune the trial (run_sweep no longer raises on it).
    cfg = load_config()
    cfg = cfg.__class__(**{**cfg.__dict__, "hallu_max": 0.2})
    hallu_phrase = cfg.hallu_phrases[0]
    samples = [SampleCer(f"s{i}", "20250704", 0.0, 100) for i in range(5)]
    hyps = [_hyp(f"s{i}", "20250704", "l", hallu_phrase) for i in range(5)]
    res = aggregate(samples, hyps, cfg)
    assert res.hallu_rate == 1.0
    assert res.flag_note is not None and "hallu" in res.flag_note
    # advisory flag surfaces in user_attrs under guardrail_flag (not pruned_reason)
    assert res.as_user_attrs()["guardrail_flag"] == res.flag_note


def test_clean_trial_has_no_flag_note():
    cfg = load_config()
    samples = [SampleCer(f"s{i}", "20250704", 0.05, 100) for i in range(5)]
    hyps = [_hyp(f"s{i}", "20250704", "l", "정상적인 한국어 전사 결과") for i in range(5)]
    res = aggregate(samples, hyps, cfg)
    assert res.flag_note is None
    assert res.hallu_rate == 0.0


def test_user_attrs_flatten_per_date():
    samples = [SampleCer("a", "20250704", 0.1, 100), SampleCer("b", "20250813", 0.2, 100)]
    hyps = [_hyp("a", "20250704", "l", "x"), _hyp("b", "20250813", "l", "y")]
    attrs = aggregate(samples, hyps).as_user_attrs()
    assert "cer_micro" in attrs
    assert "cer_20250704" in attrs and "cer_20250813" in attrs
    assert "rtf_mean" in attrs and "hallu_rate" in attrs
