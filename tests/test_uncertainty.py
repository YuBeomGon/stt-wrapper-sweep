"""tests/test_uncertainty.py
Paired bootstrap diagnostic tests.
"""

from __future__ import annotations

import pytest

from sweep.uncertainty import FileCer, paired_bootstrap_delta


def _file(sample_id: str, cer: float, ref_len: int = 100) -> FileCer:
    return FileCer(sample_id=sample_id, ref_len_chars=ref_len, edits=cer * ref_len)


def test_paired_bootstrap_detects_consistent_better_candidate():
    baseline = {f"s{i}": _file(f"s{i}", 0.20) for i in range(20)}
    candidate = {f"s{i}": _file(f"s{i}", 0.10) for i in range(20)}

    result = paired_bootstrap_delta(baseline, candidate, n_boot=200, seed=1)

    assert result is not None
    assert result.delta == pytest.approx(0.10)
    assert result.ci95_low > 0
    assert result.direction == "better"


def test_paired_bootstrap_reports_overlap_for_mixed_deltas():
    baseline = {
        "s0": _file("s0", 0.10),
        "s1": _file("s1", 0.30),
        "s2": _file("s2", 0.10),
        "s3": _file("s3", 0.30),
    }
    candidate = {
        "s0": _file("s0", 0.30),
        "s1": _file("s1", 0.10),
        "s2": _file("s2", 0.30),
        "s3": _file("s3", 0.10),
    }

    result = paired_bootstrap_delta(baseline, candidate, n_boot=200, seed=1)

    assert result is not None
    assert result.significant is False
    assert result.direction == "overlap"
