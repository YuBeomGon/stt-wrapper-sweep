"""
sweep/uncertainty.py
Paired bootstrap diagnostics for per-file CER comparisons.
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FileCer:
    sample_id: str
    ref_len_chars: int
    edits: float


@dataclass(frozen=True)
class PairedBootstrap:
    n_files: int
    delta: float
    ci95_low: float
    ci95_high: float
    significant: bool
    direction: str


def load_file_cers(path: Path) -> dict[str, FileCer]:
    """Load per-file CER stats from a `per_file.tsv` artifact."""
    out: dict[str, FileCer] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            sid = row.get("sample_id", "")
            if not sid:
                continue
            ref_len = _int(row.get("ref_len_chars"))
            cer = _float(row.get("cer"))
            out[sid] = FileCer(sample_id=sid, ref_len_chars=ref_len, edits=cer * ref_len)
    return out


def paired_bootstrap_delta(
    baseline: dict[str, FileCer],
    candidate: dict[str, FileCer],
    *,
    n_boot: int = 2000,
    seed: int = 17,
) -> PairedBootstrap | None:
    """Bootstrap `baseline_micro - candidate_micro` over paired sample IDs.

    Positive delta means the candidate is lower CER than the baseline on the sampled
    files. This is diagnostic only; best promotion still uses the configured noise
    floor threshold.
    """
    ids = sorted(set(baseline) & set(candidate))
    ids = [sid for sid in ids if baseline[sid].ref_len_chars > 0 and candidate[sid].ref_len_chars > 0]
    if not ids:
        return None

    observed = _delta_for_ids(ids, baseline, candidate)
    rng = random.Random(seed)
    deltas: list[float] = []
    n_ids = len(ids)
    for _ in range(n_boot):
        sample_ids = [ids[rng.randrange(n_ids)] for _ in range(n_ids)]
        deltas.append(_delta_for_ids(sample_ids, baseline, candidate))
    deltas.sort()
    low = _percentile_sorted(deltas, 0.025)
    high = _percentile_sorted(deltas, 0.975)
    significant = low > 0.0 or high < 0.0
    if not significant:
        direction = "overlap"
    elif high < 0.0:
        direction = "worse"
    else:
        direction = "better"
    return PairedBootstrap(
        n_files=n_ids,
        delta=observed,
        ci95_low=low,
        ci95_high=high,
        significant=significant,
        direction=direction,
    )


def paired_bootstrap_from_per_file(
    baseline_path: Path,
    candidate_path: Path,
    *,
    n_boot: int = 2000,
    seed: int = 17,
) -> PairedBootstrap | None:
    return paired_bootstrap_delta(
        load_file_cers(baseline_path),
        load_file_cers(candidate_path),
        n_boot=n_boot,
        seed=seed,
    )


def _delta_for_ids(
    ids: list[str],
    baseline: dict[str, FileCer],
    candidate: dict[str, FileCer],
) -> float:
    base_edits = cand_edits = 0.0
    base_ref = cand_ref = 0
    for sid in ids:
        b = baseline[sid]
        c = candidate[sid]
        base_edits += b.edits
        cand_edits += c.edits
        base_ref += b.ref_len_chars
        cand_ref += c.ref_len_chars
    base_cer = base_edits / base_ref if base_ref else 0.0
    cand_cer = cand_edits / cand_ref if cand_ref else 0.0
    return base_cer - cand_cer


def _percentile_sorted(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    idx = q * (len(values) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(values) - 1)
    frac = idx - lo
    return values[lo] * (1 - frac) + values[hi] * frac


def _float(value: str | None) -> float:
    try:
        return float(value or 0.0)
    except ValueError:
        return 0.0


def _int(value: str | None) -> int:
    try:
        return int(value or 0)
    except ValueError:
        return 0
