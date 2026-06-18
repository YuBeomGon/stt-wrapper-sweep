"""tests/test_scorecard.py
Scorecard diagnostics unit tests.
"""

from __future__ import annotations

import pytest

from sweep.cer_client import SampleCer, _normalize_judge
from sweep.scorecard import build_scorecard


def _sample(sid: str, cer: float, ref: str) -> SampleCer:
    return SampleCer(sid, sid.split("__", 1)[0], cer, len(_normalize_judge(ref)))


def test_scorecard_robust_cer_excludes_worst_outlier():
    refs = {
        "d__a__l": "가나다라",
        "d__b__l": "가나다라",
        "d__c__l": "가나다라",
    }
    hyps = {
        "d__a__l": "가나다라",
        "d__b__l": "가나다",
        "d__c__l": "환각환각환각환각환각",
    }
    samples = [
        _sample("d__a__l", 0.0, refs["d__a__l"]),
        _sample("d__b__l", 0.25, refs["d__b__l"]),
        _sample("d__c__l", 4.0, refs["d__c__l"]),
    ]

    out = build_scorecard(samples, refs, hyps)

    robust = out["robust_cer"]
    assert robust["worst_sample_id"] == "d__c__l"
    assert robust["cer_micro"] > robust["cer_excl_worst1"]
    assert robust["cer_excl_worst1"] == pytest.approx(0.125)


def test_scorecard_collapses_large_insert_event():
    refs = {"d__a__l": "가나다라"}
    hyps = {"d__a__l": "가나다라" + "하" * 30}
    samples = [_sample("d__a__l", 30 / 4, refs["d__a__l"])]

    out = build_scorecard(samples, refs, hyps)

    events = out["edit_events"]
    assert events["ins_events"] == 1
    assert events["ins_chars"] == 30
    assert events["largest_ins_event"]["sample_id"] == "d__a__l"
    assert events["largest_ins_event"]["chars"] == 30
    assert out["mode_signals"]["hallucination_signal"] is True


def test_scorecard_length_repeat_and_hallucination_patterns():
    refs = {
        "d__a__l": "정상 텍스트입니다",
        "d__b__l": "짧은 정답",
        "d__c__l": "반복 확인",
    }
    hyps = {
        "d__a__l": "",
        "d__b__l": "시청해주셔서 감사합니다",
        "d__c__l": "반복확인반복확인반복확인",
    }
    samples = [
        _sample("d__a__l", 1.0, refs["d__a__l"]),
        _sample("d__b__l", 2.0, refs["d__b__l"]),
        _sample("d__c__l", 1.0, refs["d__c__l"]),
    ]

    out = build_scorecard(samples, refs, hyps)

    assert out["length"]["empty_output_rate"] == pytest.approx(1 / 3)
    assert out["length"]["too_short_rate"] == pytest.approx(1 / 3)
    assert out["repeat"]["repeated_text_rate"] == pytest.approx(1 / 3)
    assert out["hallucination"]["pattern_hits_total"] == 1
    assert out["mode_signals"]["drop_signal"] is True


def test_scorecard_format_secondary_detects_spacing_sensitive_gap():
    refs = {"d__a__l": "안녕 하세요"}
    hyps = {"d__a__l": "안녕하세요"}
    samples = [_sample("d__a__l", 0.0, refs["d__a__l"])]

    out = build_scorecard(samples, refs, hyps)

    assert out["format_secondary"]["spacing_sensitive_cer"] > 0
    assert out["format_secondary"]["delta_vs_judge"] > 0
    assert out["mode_signals"]["format_secondary_signal"] is True
