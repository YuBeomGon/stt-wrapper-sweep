"""CER backend tests — in-process only (the evaluating-cer HTTP API is not used)."""

from __future__ import annotations

import pytest

from sweep.cer_client import SampleCer, score
from sweep.config import load_config


def _cfg(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return load_config()


def test_judge_is_default_backend():
    assert load_config().cer_backend == "judge"


def test_jiwer_scores_per_sample_and_recovers_date(monkeypatch):
    cfg = _cfg(monkeypatch, CER_BACKEND="jiwer")
    pairs = [
        ("안녕 하세요", "안녕 하세요", "20250704__s1__l"),   # exact -> cer 0
        ("가나다 라마", "가나다", "20250715__s2__l"),         # partial -> cer > 0
    ]
    out = score(pairs, cfg)
    assert [r.sample_id for r in out] == ["20250704__s1__l", "20250715__s2__l"]
    assert out[0].date == "20250704" and out[1].date == "20250715"
    assert out[0].cer == 0.0
    assert out[1].cer > 0.0
    # ref_len_chars on the SAME normalized text as cer (internal single space kept,
    # matching ct2-lm-fusion-runner normalize_text) — so "안녕 하세요" = 6 chars
    assert out[0].ref_len_chars == len("안녕 하세요")
    assert all(isinstance(r, SampleCer) for r in out)


def test_jiwer_normalization_matches_runner(monkeypatch):
    cfg = _cfg(monkeypatch, CER_BACKEND="jiwer")
    # digit-grouping commas dropped + whitespace collapsed + stripped, like the
    # domain eval-of-record; ref==hyp after normalization -> cer 0.
    out = score([("  1,000 원  입니다 ", "1000 원 입니다", "20250704__s__l")], cfg)
    assert out[0].cer == 0.0
    assert out[0].ref_len_chars == len("1000 원 입니다")


def test_empty_pairs(monkeypatch):
    assert score([], _cfg(monkeypatch, CER_BACKEND="jiwer")) == []


def test_evaluator_lib_not_wired_yet(monkeypatch):
    cfg = _cfg(monkeypatch, CER_BACKEND="evaluator_lib")
    with pytest.raises(NotImplementedError):
        score([("a", "b", "20250704__s__l")], cfg)


def test_unknown_backend_raises(monkeypatch):
    cfg = _cfg(monkeypatch, CER_BACKEND="bogus")
    with pytest.raises(ValueError):
        score([("a", "b", "20250704__s__l")], cfg)
