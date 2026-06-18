"""Auxiliary metrics — adapted from ``ct2_lm_fusion_runner.metrics``.

Only the four metrics the sweep needs (implementation_plan.md §3 task2) are
exposed: ``hallucination_phrase_hit_rate``, ``repeated_text_rate``,
``length_ratio_stats``, ``no_speech_hallucination_rate``.  These are vendored (not
imported) so the sweep does not take a hard dependency on the ct2-runner package or
its jiwer import; the logic matches the source 1:1.
"""

from __future__ import annotations


def _compact_spaces(text: str) -> str:
    return "".join(str(text).split())


def repeated_text_rate(hyps: list[str], n: int = 3, max_repeat: int = 3) -> float:
    """Fraction of hyps containing any n-gram repeated more than ``max_repeat`` times."""
    if not hyps:
        return 0.0
    flagged = 0
    for hyp in hyps:
        words = hyp.split()
        if len(words) < n:
            continue
        counts: dict[tuple[str, ...], int] = {}
        for index in range(len(words) - n + 1):
            gram = tuple(words[index : index + n])
            counts[gram] = counts.get(gram, 0) + 1
        if any(count > max_repeat for count in counts.values()):
            flagged += 1
    return flagged / len(hyps)


def length_ratio_stats(refs: list[str], hyps: list[str], outlier: float = 2.0) -> dict[str, float]:
    """Mean hyp/ref char-length ratio and the rate of ratios above ``outlier``."""
    ratios: list[float] = []
    for ref, hyp in zip(refs, hyps):
        ref_len = len(_compact_spaces(ref))
        if ref_len:
            ratios.append(len(_compact_spaces(hyp)) / ref_len)
    if not ratios:
        return {"mean_ratio": 0.0, "outlier_rate": 0.0}
    return {
        "mean_ratio": sum(ratios) / len(ratios),
        "outlier_rate": sum(1 for ratio in ratios if ratio > outlier) / len(ratios),
    }


def hallucination_phrase_hit_rate(hyps: list[str], phrases: list[str]) -> float:
    """Fraction of hyps containing any known hallucination phrase."""
    if not hyps or not phrases:
        return 0.0
    hits = sum(1 for hyp in hyps if any(phrase in hyp for phrase in phrases))
    return hits / len(hyps)


def no_speech_hallucination_rate(
    refs: list[str],
    hyps: list[str],
    ref_max_chars: int = 2,
    hyp_min_chars: int = 5,
) -> float:
    """Fraction of near-empty refs that got a non-trivial hyp (no-speech hallucination)."""
    near_empty = hallucinated = 0
    for ref, hyp in zip(refs, hyps):
        if len(_compact_spaces(ref)) <= ref_max_chars:
            near_empty += 1
            if len(_compact_spaces(hyp)) >= hyp_min_chars:
                hallucinated += 1
    return hallucinated / near_empty if near_empty else 0.0
