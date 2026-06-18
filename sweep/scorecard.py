"""
sweep/scorecard.py
Record-only evaluation scorecard diagnostics for sweep runs.
"""

from __future__ import annotations

import re
from typing import Any

from rapidfuzz.distance import Levenshtein

from sweep.cer_client import SampleCer, _normalize, _normalize_judge

SCORECARD_VERSION = 1

HALLUCINATION_PATTERNS: tuple[str, ...] = (
    r"기상캐스터\s*배혜지",
    r"시청자여러분",
    r"이\s*시각\s*세계였습니다",
    r"시청해주셔서\s*감사합니다",
    r"한글자막\s*by\s*.+",
    r"다음\s*영상에서\s*만나요",
    r"자막\s*제공",
    r"광고를\s*포함",
)
_HALLUCINATION_RE = [re.compile(p, re.IGNORECASE) for p in HALLUCINATION_PATTERNS]


def build_scorecard(
    samples: list[SampleCer],
    refs_by_id: dict[str, str],
    hyps_by_id: dict[str, str],
    segments_by_id: dict[str, list[dict[str, object]]] | None = None,
) -> dict[str, object]:
    """Build record-only diagnostics without changing the primary CER objective."""
    del segments_by_id  # reserved for later localization; keep API stable now.

    usable = [s for s in samples if s.ref_len_chars > 0]
    per_file = [_file_row(s, refs_by_id, hyps_by_id) for s in usable]
    event_rows = [event for row in per_file for event in row["events"]]

    return {
        "version": SCORECARD_VERSION,
        "robust_cer": _robust_cer(usable),
        "edit_events": _edit_event_summary(event_rows),
        "length": _length_summary(per_file),
        "repeat": _repeat_summary(per_file),
        "hallucination": _hallucination_summary(per_file),
        "format_secondary": _format_secondary_summary(per_file),
        "mode_signals": _mode_signals(per_file, event_rows),
    }


def _micro_cer(samples: list[SampleCer]) -> float:
    num = 0.0
    den = 0
    for s in samples:
        if s.ref_len_chars <= 0:
            continue
        num += s.cer * s.ref_len_chars
        den += s.ref_len_chars
    return num / den if den else 0.0


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    idx = q * (len(xs) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(xs) - 1)
    frac = idx - lo
    return xs[lo] * (1 - frac) + xs[hi] * frac


def _robust_cer(samples: list[SampleCer]) -> dict[str, object]:
    if not samples:
        return {
            "cer_micro": 0.0,
            "cer_excl_worst1": 0.0,
            "cer_trimmed_mean": 0.0,
            "cer_p50": None,
            "cer_p90": None,
            "cer_max": None,
            "worst_sample_id": None,
        }

    worst = max(samples, key=lambda s: s.cer)
    excl = [s for s in samples if s.sample_id != worst.sample_id]
    cers = [s.cer for s in samples]
    trimmed = sorted(cers)
    if len(trimmed) >= 5:
        trimmed = trimmed[1:-1]

    return {
        "cer_micro": _micro_cer(samples),
        "cer_excl_worst1": _micro_cer(excl) if excl else _micro_cer(samples),
        "cer_trimmed_mean": sum(trimmed) / len(trimmed) if trimmed else 0.0,
        "cer_p50": _quantile(cers, 0.5),
        "cer_p90": _quantile(cers, 0.9),
        "cer_max": max(cers),
        "worst_sample_id": worst.sample_id,
    }


def _file_row(
    sample: SampleCer,
    refs_by_id: dict[str, str],
    hyps_by_id: dict[str, str],
) -> dict[str, Any]:
    ref_raw = refs_by_id.get(sample.sample_id, "")
    hyp_raw = hyps_by_id.get(sample.sample_id, "")
    ref_norm = _normalize_judge(ref_raw)
    hyp_norm = _normalize_judge(hyp_raw)
    ref_secondary = _normalize(ref_raw)
    hyp_secondary = _normalize(hyp_raw)
    ref_len = len(ref_norm)
    hyp_len = len(hyp_norm)
    secondary_ref_len = len(ref_secondary)
    secondary_edits = (
        Levenshtein.distance(ref_secondary, hyp_secondary)
        if secondary_ref_len
        else 0
    )
    length_ratio = hyp_len / ref_len if ref_len else None
    repeated = _has_repeated_text(hyp_norm)
    halluc_hits, _spans = _hallucination_scan(hyp_raw)
    return {
        "sample_id": sample.sample_id,
        "date": sample.date,
        "cer": sample.cer,
        "ref_len": ref_len,
        "hyp_len": hyp_len,
        "length_ratio": length_ratio,
        "empty": hyp_len == 0,
        "too_short": length_ratio is not None and length_ratio < 0.5,
        "too_long": length_ratio is not None and length_ratio > 2.0,
        "repeated": repeated,
        "hallucination_hits": halluc_hits,
        "secondary_ref_len": secondary_ref_len,
        "secondary_edits": secondary_edits,
        "events": _collapse_edit_events(sample.sample_id, ref_norm, hyp_norm),
    }


def _has_repeated_text(hyp_norm: str, n: int = 4, min_repeat: int = 3) -> bool:
    if len(hyp_norm) < n * min_repeat:
        return False
    for i in range(len(hyp_norm) - n * min_repeat + 1):
        gram = hyp_norm[i : i + n]
        if all(hyp_norm[i + k * n : i + (k + 1) * n] == gram for k in range(min_repeat)):
            return True
    return False


def _hallucination_scan(hyp_raw: str) -> tuple[int, list[dict[str, Any]]]:
    spans: list[dict[str, Any]] = []
    for pattern, regex in zip(HALLUCINATION_PATTERNS, _HALLUCINATION_RE):
        for match in regex.finditer(hyp_raw or ""):
            spans.append({
                "pattern": pattern,
                "start": match.start(),
                "end": match.end(),
            })
    return len(spans), spans


def _collapse_edit_events(sample_id: str, ref_norm: str, hyp_norm: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for op in Levenshtein.editops(ref_norm, hyp_norm):
        kind = _event_kind(op.tag)
        if events and _is_contiguous(events[-1], op, kind):
            events[-1]["chars"] += 1
            events[-1]["last_src_pos"] = op.src_pos
            events[-1]["last_dest_pos"] = op.dest_pos
            continue
        events.append({
            "sample_id": sample_id,
            "kind": kind,
            "chars": 1,
            "first_src_pos": op.src_pos,
            "first_dest_pos": op.dest_pos,
            "last_src_pos": op.src_pos,
            "last_dest_pos": op.dest_pos,
        })
    return events


def _event_kind(tag: str) -> str:
    if tag == "replace":
        return "sub"
    if tag == "delete":
        return "del"
    if tag == "insert":
        return "ins"
    return tag


def _is_contiguous(prev: dict[str, Any], op: Any, kind: str) -> bool:
    if prev["kind"] != kind:
        return False
    if kind == "ins":
        return op.dest_pos == int(prev["last_dest_pos"]) + 1
    if kind == "del":
        return op.src_pos == int(prev["last_src_pos"]) + 1
    return (
        op.src_pos == int(prev["last_src_pos"]) + 1
        and op.dest_pos == int(prev["last_dest_pos"]) + 1
    )


def _edit_event_summary(events: list[dict[str, Any]]) -> dict[str, object]:
    by_kind = {"sub": [], "del": [], "ins": []}
    for event in events:
        by_kind.setdefault(str(event["kind"]), []).append(event)

    def largest(kind: str) -> dict[str, object] | None:
        items = by_kind.get(kind, [])
        if not items:
            return None
        e = max(items, key=lambda item: int(item["chars"]))
        return {"sample_id": e["sample_id"], "kind": e["kind"], "chars": e["chars"]}

    largest_any = None
    if events:
        e = max(events, key=lambda item: int(item["chars"]))
        largest_any = {"sample_id": e["sample_id"], "kind": e["kind"], "chars": e["chars"]}

    return {
        "sub_events": len(by_kind.get("sub", [])),
        "del_events": len(by_kind.get("del", [])),
        "ins_events": len(by_kind.get("ins", [])),
        "sub_chars": sum(int(e["chars"]) for e in by_kind.get("sub", [])),
        "del_chars": sum(int(e["chars"]) for e in by_kind.get("del", [])),
        "ins_chars": sum(int(e["chars"]) for e in by_kind.get("ins", [])),
        "largest_event": largest_any,
        "largest_ins_event": largest("ins"),
        "largest_del_event": largest("del"),
    }


def _length_summary(rows: list[dict[str, Any]]) -> dict[str, object]:
    ratios = [float(r["length_ratio"]) for r in rows if r["length_ratio"] is not None]
    n = len(rows)
    return {
        "mean": sum(ratios) / len(ratios) if ratios else 0.0,
        "p05": _quantile(ratios, 0.05),
        "p95": _quantile(ratios, 0.95),
        "empty_output_rate": _rate(rows, "empty"),
        "too_short_rate": _rate(rows, "too_short"),
        "too_long_rate": _rate(rows, "too_long"),
        "n_files": n,
    }


def _repeat_summary(rows: list[dict[str, Any]]) -> dict[str, object]:
    return {
        "repeated_text_rate": _rate(rows, "repeated"),
        "repeated_files": [r["sample_id"] for r in rows if r["repeated"]],
    }


def _hallucination_summary(rows: list[dict[str, Any]]) -> dict[str, object]:
    hit_files = [r["sample_id"] for r in rows if int(r["hallucination_hits"]) > 0]
    hits_total = sum(int(r["hallucination_hits"]) for r in rows)
    return {
        "pattern_hits_total": hits_total,
        "hit_rate": len(hit_files) / len(rows) if rows else 0.0,
        "hit_files": hit_files,
    }


def _format_secondary_summary(rows: list[dict[str, Any]]) -> dict[str, object]:
    secondary_ref = sum(int(r["secondary_ref_len"]) for r in rows)
    secondary_edits = sum(int(r["secondary_edits"]) for r in rows)
    secondary_cer = secondary_edits / secondary_ref if secondary_ref else 0.0
    judge_ref = sum(int(r["ref_len"]) for r in rows)
    judge_edits = sum(float(r["cer"]) * int(r["ref_len"]) for r in rows)
    judge_cer = judge_edits / judge_ref if judge_ref else 0.0
    return {
        "spacing_sensitive_cer": secondary_cer,
        "delta_vs_judge": secondary_cer - judge_cer,
    }


def _rate(rows: list[dict[str, Any]], key: str) -> float:
    return sum(1 for r in rows if r[key]) / len(rows) if rows else 0.0


def _mode_signals(rows: list[dict[str, Any]], events: list[dict[str, Any]]) -> dict[str, object]:
    largest_ins = _largest_kind(events, "ins")
    largest_del = _largest_kind(events, "del")
    sub_chars = sum(int(e["chars"]) for e in events if e["kind"] == "sub")
    total_chars = sum(int(e["chars"]) for e in events)
    normal_length_rows = [
        r for r in rows
        if r["length_ratio"] is not None and 0.5 <= float(r["length_ratio"]) <= 2.0
    ]
    halluc = (
        (largest_ins is not None and int(largest_ins["chars"]) >= 20)
        or any(r["too_long"] for r in rows)
        or any(r["repeated"] for r in rows)
        or any(int(r["hallucination_hits"]) > 0 for r in rows)
    )
    drop = (
        (largest_del is not None and int(largest_del["chars"]) >= 20)
        or any(r["empty"] for r in rows)
        or any(r["too_short"] for r in rows)
    )
    confusion = bool(normal_length_rows and total_chars and (sub_chars / total_chars) >= 0.5)
    format_secondary = _format_secondary_summary(rows)
    return {
        "hallucination_signal": halluc,
        "drop_signal": drop,
        "confusion_signal": confusion,
        "format_secondary_signal": float(format_secondary["delta_vs_judge"]) > 0.01,
    }


def _largest_kind(events: list[dict[str, Any]], kind: str) -> dict[str, Any] | None:
    items = [e for e in events if e["kind"] == kind]
    return max(items, key=lambda e: int(e["chars"])) if items else None
