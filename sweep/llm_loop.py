"""LLM-in-the-loop sweep: evaluate ONE explicit config (no Optuna / no Bayesian).

The optimizer is the LLM in the Claude Code chat, not TPE.  Each call evaluates a
single decoder config on the FULL judge eval-of-record (35 files: 11/11/13), records
a full experiment (config + multi-faceted CER + inference time + per-file + SRT),
updates ``best.json``, and appends to ``ledger.jsonl``.

Constraints (enforced):
- Only the search surface is tunable — ``build_options_from_params`` rejects any key
  outside ``ALLOWED_SEARCH_KEYS`` (the frozen base is off-limits).
- CER = judge ``corpus_cer`` (``CER_BACKEND=judge`` default), micro-aggregated.

Layout (``experiments/`` at repo root; override with ``EXPERIMENTS_DIR``):
    experiments/
      ledger.jsonl            one compact line per run (history scan)
      best.json               current best (auto-updated on improvement)
      journal.md              LLM analysis journal (observations/hypotheses/decisions)
      <run_id>/
        config.json           search params + full resolved DecodeOptions + env/model/ts
        metrics.json          multi-faceted CER + inference time + breakdown + worst
        per_file.tsv          per-file ref/hyp/cer/rtf
        srt/<sample_id>.srt   full transcription with timestamps (record only)

CLI (run a full eval in BACKGROUND — ~8-24 min, over the foreground limit):
    python -m sweep.llm_loop --params-file next.json --run-id iter003 --note "why"
    python -m sweep.llm_loop --summary          # compact history table + best

Token discipline: read the printed 2-line summary (or --summary); never cat SRT /
per_file.tsv; pull a few short worst_files snippets from metrics.json only when stuck.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
from rapidfuzz.distance import Levenshtein

from sweep import audio_profile as _ap
from sweep.backfill_scorecards import backfill_experiment
from sweep.cer_client import SampleCer, _normalize, _normalize_judge, score
from sweep.config import Config, load_config
from sweep.objective import micro_cer
from sweep.run_sweep import _WS_TSV, iter_scored_rows
from sweep.search_space import BEST_ANCHOR, build_options_from_params
from sweep.scorecard import build_scorecard
from sweep.transcribe import ChannelHyp
from sweep.uncertainty import paired_bootstrap_from_per_file

log = logging.getLogger("sweep.llm_loop")

_REPO_DIR = Path(__file__).resolve().parent.parent

# run_id must be a safe single path segment (no separators / traversal).
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

# Completion marker written into a run dir as the FINAL finalize step. Its presence is
# the source of truth that a run is fully consistent (artifacts promoted AND ledger/best
# updated). A run dir without it = a crash between promote and finalize -> heal-able.
_RECORD_DONE = "record_status.json"

# Expected scored-file counts (full judge eval-of-record). Hard rule, but overridable
# via EVAL_EXPECTED_COUNTS="20250704:11,20250715:11,20250813:13" if the data set
# legitimately changes — a guard against a wrong/subset MANIFEST_PATH polluting records.
_DEFAULT_EXPECTED_COUNTS: dict[str, int] = {
    "20250704": 11, "20250715": 11, "20250813": 13,
}


# An "experiment" is one isolated campaign of runs (its own ledger/best/journal + run
# dirs). Selecting a fresh name gives a clean slate without colliding with prior runs;
# the old campaign stays intact under its own name. Layout:
#   <EXPERIMENTS_DIR>/<experiment>/{ledger.jsonl,best.json,journal.md,<run_id>/}
_DEFAULT_EXPERIMENT = "default"
# experiment name must be one safe path segment (same rule as run_id).
_EXP_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def experiments_root() -> Path:
    """The container of ALL experiment campaigns (override with ``EXPERIMENTS_DIR``)."""
    return Path(os.environ.get("EXPERIMENTS_DIR", str(_REPO_DIR / "experiments")))


def experiment_name() -> str:
    """Active experiment campaign (``EXPERIMENT_NAME`` env, default ``default``)."""
    name = os.environ.get("EXPERIMENT_NAME", _DEFAULT_EXPERIMENT)
    if not _EXP_NAME_RE.match(name):
        raise ValueError(
            f"invalid EXPERIMENT_NAME {name!r}: must match {_EXP_NAME_RE.pattern} "
            f"(one path segment, no separators)"
        )
    return name


def _legacy_default_layout_exists(root: Path) -> bool:
    """Old layout before experiment namespaces: records lived directly under root."""
    return any((root / name).exists() for name in ("ledger.jsonl", "best.json", "journal.md"))


def _use_legacy_default_layout(root: Path, name: str) -> bool:
    """Keep existing root-level default campaigns visible after namespace upgrade."""
    if name != _DEFAULT_EXPERIMENT:
        return False
    namespaced_ledger = root / _DEFAULT_EXPERIMENT / "ledger.jsonl"
    return _legacy_default_layout_exists(root) and not namespaced_ledger.exists()


def _experiment_dir(root: Path, name: str) -> Path:
    if _use_legacy_default_layout(root, name):
        return root
    return root / name


def experiments_dir() -> Path:
    """Directory of the ACTIVE experiment — where ledger/best/journal/run dirs live."""
    return _experiment_dir(experiments_root(), experiment_name())


def list_experiments() -> list[str]:
    """Campaign names under the root that contain a ledger (i.e. have real runs)."""
    root = experiments_root()
    if not root.exists():
        return []
    names = {
        d.name for d in root.iterdir()
        if d.is_dir() and not d.name.startswith(".") and (d / "ledger.jsonl").exists()
    }
    if _legacy_default_layout_exists(root):
        names.add(_DEFAULT_EXPERIMENT)
    return sorted(names)


def _expected_counts() -> dict[str, int]:
    raw = os.environ.get("EVAL_EXPECTED_COUNTS")
    if not raw:
        return dict(_DEFAULT_EXPECTED_COUNTS)
    out: dict[str, int] = {}
    for part in raw.split(","):
        date, _, cnt = part.partition(":")
        out[date.strip()] = int(cnt)
    return out


@dataclass
class FileDiag:
    sample_id: str
    date: str
    cer: float
    ref_chars: int
    sub: int
    dele: int
    ins: int
    ref: str
    hyp: str


def _edit_breakdown(ref_norm: str, hyp_norm: str) -> tuple[int, int, int]:
    """sub / del / ins counts on judge-normalized text (rapidfuzz editops)."""
    sub = dele = ins = 0
    for op in Levenshtein.editops(ref_norm, hyp_norm):
        if op.tag == "replace":
            sub += 1
        elif op.tag == "delete":
            dele += 1
        elif op.tag == "insert":
            ins += 1
    return sub, dele, ins


def _quantile(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    idx = q * (len(s) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] * (1 - (idx - lo)) + s[hi] * (idx - lo)


def _fmt_ts(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _write_srt(path: Path, hyp: ChannelHyp) -> None:
    lines: list[str] = []
    for i, seg in enumerate(hyp.segments or [], start=1):
        start = float(getattr(seg, "start", 0.0) or 0.0)
        end = float(getattr(seg, "end", start) or start)
        text = (getattr(seg, "text", "") or "").strip()
        lines.append(str(i))
        lines.append(f"{_fmt_ts(start)} --> {_fmt_ts(end)}")
        lines.append(text)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _multifaceted(diags: list[FileDiag], samples: list[SampleCer]) -> dict[str, Any]:
    usable = [s for s in samples if s.ref_len_chars > 0]
    cer_micro = micro_cer(usable)
    per_file = [d.cer for d in diags]
    cer_macro = sum(per_file) / len(per_file) if per_file else 0.0
    # per-folder micro
    by_date: dict[str, list[SampleCer]] = {}
    for s in usable:
        by_date.setdefault(s.date, []).append(s)
    cer_by_date = {d: micro_cer(v) for d, v in sorted(by_date.items())}
    tot_sub = sum(d.sub for d in diags)
    tot_del = sum(d.dele for d in diags)
    tot_ins = sum(d.ins for d in diags)
    tot = tot_sub + tot_del + tot_ins
    return {
        "cer_micro": cer_micro,
        "cer_macro": cer_macro,
        "cer_by_date": cer_by_date,
        "cer_dist": {
            "p50": _quantile(per_file, 0.5),
            "p90": _quantile(per_file, 0.9),
            "max": max(per_file) if per_file else 0.0,
        },
        "edit_breakdown": {
            "sub_ratio": (tot_sub / tot) if tot else 0.0,
            "del_ratio": (tot_del / tot) if tot else 0.0,
            "ins_ratio": (tot_ins / tot) if tot else 0.0,
            "total_edits": tot,
        },
    }


# a segment whose mean token logprob is below this is "low confidence" (matches the
# anchor's logprob_threshold scale).
_LOW_CONF_LOGPROB = -1.0


def _segment_rows(hyps: list[ChannelHyp]) -> dict[str, list[dict[str, Any]]]:
    """Per-file list of segment diagnostics (exact, ref-free): time/dur/chars/rate/conf."""
    by_id: dict[str, list[dict[str, Any]]] = {}
    for h in hyps:
        sid = f"{h.date}__{h.stem}__{h.channel}"
        rows: list[dict[str, Any]] = []
        for seg in (h.segments or []):
            start = float(getattr(seg, "start", 0.0) or 0.0)
            end = float(getattr(seg, "end", start) or start)
            dur = max(0.0, end - start)
            nchars = len(_normalize_judge(getattr(seg, "text", "") or ""))
            lp = getattr(seg, "logprob", None)
            rows.append({
                "start": round(start, 3), "end": round(end, 3), "dur": round(dur, 3),
                "n_chars": nchars,
                "char_rate": round(nchars / dur, 3) if dur > 0.05 else 0.0,
                "logprob": (float(lp) if lp is not None else None),
                "no_speech_prob": float(getattr(seg, "no_speech_prob", 0.0) or 0.0),
            })
        by_id[sid] = rows
    return by_id


def _seg_summary(segs: list[dict[str, Any]]) -> dict[str, Any]:
    lps = [s["logprob"] for s in segs if s["logprob"] is not None]
    rates = [s["char_rate"] for s in segs if s["char_rate"] > 0]
    return {
        "n": len(segs),
        "mean_logprob": round(sum(lps) / len(lps), 3) if lps else None,
        "min_logprob": round(min(lps), 3) if lps else None,
        "n_low_conf": sum(1 for v in lps if v < _LOW_CONF_LOGPROB),
        "max_char_rate": round(max(rates), 3) if rates else 0.0,
        "mean_char_rate": round(sum(rates) / len(rates), 3) if rates else 0.0,
    }


def _segment_confidence(all_segs: list[dict[str, Any]]) -> dict[str, Any]:
    """Corpus segment-confidence aggregate, incl. mean logprob by speed tercile."""
    lps = [s["logprob"] for s in all_segs if s["logprob"] is not None]
    speed = sorted((s for s in all_segs if s["char_rate"] > 0 and s["logprob"] is not None),
                   key=lambda s: s["char_rate"])
    by_speed: dict[str, float | None] = {"slow": None, "med": None, "fast": None}
    if len(speed) >= 3:
        third = len(speed) // 3
        bins = {"slow": speed[:third], "med": speed[third:2 * third], "fast": speed[2 * third:]}
        for k, group in bins.items():
            gl = [s["logprob"] for s in group]
            by_speed[k] = round(sum(gl) / len(gl), 3) if gl else None
    return {
        "n_segments": len(all_segs),
        "logprob_p10": round(_quantile(lps, 0.1), 3) if lps else None,
        "logprob_p50": round(_quantile(lps, 0.5), 3) if lps else None,
        "n_low_conf": sum(1 for v in lps if v < _LOW_CONF_LOGPROB),
        "low_conf_ratio": round(sum(1 for v in lps if v < _LOW_CONF_LOGPROB) / len(lps), 3) if lps else 0.0,
        "mean_logprob_by_speed": by_speed,
    }


def _audio_summary(profiles: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Dataset-level audio summary over files with an available profile."""
    avail = [p for p in profiles.values() if p.get("available")]
    if not avail:
        return {"n_profiled": 0}

    def _med(key: str) -> float:
        xs = [p[key] for p in avail if key in p]
        return round(float(np.median(xs)), 3) if xs else 0.0

    rates = [p["speech_rate"] for p in avail if p.get("speech_rate")]
    return {
        "n_profiled": len(avail),
        "speech_rate_median": _med("speech_rate"),
        "speech_rate_max": round(max(rates), 3) if rates else 0.0,
        "pause_ratio_median": _med("pause_ratio"),
        "longest_voiced_run_s_median": _med("longest_voiced_run_s"),
    }


def evaluate_config(
    params: dict[str, Any],
    *,
    run_id: str,
    note: str = "",
    cfg: Config | None = None,
    engine: Any | None = None,
    transcribe_fn: Callable[..., ChannelHyp] | None = None,
    score_fn: Callable[..., list[SampleCer]] = score,
    worst_k: int = 4,
    snippet_chars: int = 160,
    write_srt: bool = True,
    require_judge: bool = True,
) -> dict[str, Any]:
    """Evaluate one config on the full judge eval-of-record; record experiment; return metrics."""
    cfg = cfg or load_config()

    # --- fail-fast guards (before any GPU work / disk write) ---------------
    if not _RUN_ID_RE.match(run_id):
        raise ValueError(
            f"invalid run_id {run_id!r}: must match {_RUN_ID_RE.pattern} (no path separators)"
        )
    if require_judge and cfg.cer_backend != "judge":
        raise RuntimeError(
            f"CER_BACKEND must be 'judge' for the eval-of-record, got {cfg.cer_backend!r}; "
            f"a non-judge backend would record a mixed metric. Set CER_BACKEND=judge."
        )
    run_dir = experiments_dir() / run_id
    if run_dir.exists():
        if _is_committed(run_dir):
            raise FileExistsError(
                f"run_id {run_id!r} already recorded at {run_dir} — pick a new id (no overwrite)"
            )
        if (run_dir / "metrics.json").exists():
            # promoted but never finalized (crash between os.replace and the marker):
            # heal from the already-complete artifacts — no GPU re-eval — and return.
            log.warning("run_id %r has artifacts but no completion marker; finalizing "
                        "from disk (no re-eval)", run_id)
            note2, metrics2, eff2 = _load_recorded(run_dir)
            _finalize(experiments_dir(), run_id, note2, metrics2, eff2)
            return metrics2
        # a broken/empty leftover (e.g. an interrupted pre-staging-era run): clear it.
        log.warning("clearing incomplete run dir %s (no metrics) before retry", run_dir)
        shutil.rmtree(run_dir)

    # validates + composes (rejects non-search keys and out-of-range/typed values)
    opts = build_options_from_params(params, align_supported=cfg.align_supported)

    from sweep.build_manifest import read_manifest

    rows = read_manifest(cfg.manifest_path)
    if not rows:
        raise RuntimeError(f"manifest empty: {cfg.manifest_path}")
    scored = iter_scored_rows(rows)

    # enforce the full eval-of-record contract: a wrong/subset manifest must not
    # silently produce a partial eval that gets logged as if it were complete.
    n_by_date: dict[str, int] = {}
    for _r, _sid, _ref in scored:
        n_by_date[_r.date] = n_by_date.get(_r.date, 0) + 1
    expected = _expected_counts()
    if n_by_date != expected:
        raise RuntimeError(
            f"scored file count {dict(sorted(n_by_date.items()))} != expected "
            f"{dict(sorted(expected.items()))} (total {sum(n_by_date.values())} vs "
            f"{sum(expected.values())}); check MANIFEST_PATH or set EVAL_EXPECTED_COUNTS."
        )

    # decode-independent audio profile (cached dataset-level, shared across campaigns)
    profile_items = [
        (sid, r.wav_path, len(_normalize_judge(ref))) for r, sid, ref in scored
    ]
    profiles = _ap.load_or_build(profile_items, experiments_root() / "audio_profile.json")

    if transcribe_fn is None:
        from sweep.transcribe import transcribe_one as transcribe_fn  # type: ignore
    if engine is None:
        from sweep.engine import build_engine

        engine = build_engine(cfg)

    # Stage all writes under a sibling .staging dir and atomically promote to run_dir
    # only after the experiment fully records.  A mid-eval failure thus leaves run_dir
    # uncreated (so the same run_id is retryable) instead of a half-written dir that the
    # no-overwrite guard would brick.  A stale staging dir from a prior crash is cleared.
    staging = experiments_dir() / f".staging-{run_id}"
    if staging.exists():
        shutil.rmtree(staging)
    srt_dir = staging / "srt"
    if write_srt:
        srt_dir.mkdir(parents=True, exist_ok=True)
    else:
        staging.mkdir(parents=True, exist_ok=True)

    try:
        hyps: list[ChannelHyp] = []
        running: list[SampleCer] = []
        refs_by_id: dict[str, str] = {}
        diags: list[FileDiag] = []

        for row, sample_id, ref_text in scored:
            hyp = transcribe_fn(engine, row.wav_path, row.date, row.channel, opts, stem=row.stem)
            hyps.append(hyp)
            refs_by_id[sample_id] = ref_text
            s = score_fn([(ref_text, hyp.text, sample_id)], cfg)[0]
            running.append(s)
            rn, hn = _normalize_judge(ref_text), _normalize_judge(hyp.text)
            sub, dele, ins = _edit_breakdown(rn, hn)
            diags.append(FileDiag(sample_id, row.date, s.cer, s.ref_len_chars,
                                  sub, dele, ins, rn[:snippet_chars], hn[:snippet_chars]))
            if write_srt:
                _write_srt(srt_dir / f"{sample_id}.srt", hyp)

        facets = _multifaceted(diags, running)
        timing = _timing(hyps)
        jiwer_corpus = _jiwer_corpus(refs_by_id, hyps)
        worst = sorted(diags, key=lambda d: d.cer, reverse=True)[:worst_k]

        # audio + segment-confidence diagnostics (decode-independent audio; exact seg conf)
        seg_by_id = _segment_rows(hyps)
        all_segs = [s for rows in seg_by_id.values() for s in rows]
        seg_conf = _segment_confidence(all_segs)
        audio_sum = _audio_summary(profiles)
        hyps_by_id = {_sample_id(h): h.text for h in hyps}
        scorecard = build_scorecard(running, refs_by_id, hyps_by_id, seg_by_id)

        def _worst_audio(sid: str) -> dict[str, Any]:
            p = profiles.get(sid, {})
            return {k: p[k] for k in ("speech_rate", "pause_ratio", "longest_voiced_run_s")
                    if k in p}

        metrics: dict[str, Any] = {
            "run_id": run_id,
            "note": note,
            "n_files": len(scored),
            "n_by_date": dict(sorted(n_by_date.items())),
            **facets,
            "jiwer_corpus_ref": jiwer_corpus,
            "timing": timing,
            "audio_summary": audio_sum,
            "segment_confidence": seg_conf,
            "scorecard": scorecard,
            "worst_files": [
                {"sample_id": d.sample_id, "cer": round(d.cer, 4), "ref_chars": d.ref_chars,
                 "sub": d.sub, "del": d.dele, "ins": d.ins,
                 "audio": _worst_audio(d.sample_id), "seg": _seg_summary(seg_by_id.get(d.sample_id, [])),
                 "ref": d.ref, "hyp": d.hyp}
                for d in worst
            ],
        }

        # ledger/best store the RESOLVED (anchor-filled) params so a best is self-contained
        # and reproducible even if BEST_ANCHOR later changes (config.json keeps raw intent).
        effective = {**BEST_ANCHOR, **params}

        # write per-run artifacts into staging, then atomically promote to the final run_dir;
        # only after that do we touch the shared ledger/journal/best so a crash before the
        # promote leaves NO partial record (and run_dir free to retry).
        _write_run_artifacts(staging, cfg, run_id, params, effective, opts, note, metrics,
                             running, hyps, refs_by_id)
        os.replace(staging, run_dir)  # atomic (same filesystem); run_dir was guaranteed absent
    except BaseException:
        # any failure before the promote: drop the partial staging dir so the same
        # run_id stays clean and retryable (run_dir was never created).
        shutil.rmtree(staging, ignore_errors=True)
        raise

    # finalize is idempotent + marker-terminated: if it fails after the promote, the
    # run dir survives without a marker and the next same-run_id call (or --summary
    # reconcile) heals it from disk — no inconsistent committed state.
    _finalize(experiments_dir(), run_id, note, metrics, effective)
    return metrics


def _timing(hyps: list[ChannelHyp]) -> dict[str, Any]:
    total_audio = sum(h.audio_sec for h in hyps)
    total_decode = sum(h.rtf * h.audio_sec for h in hyps)
    rtf_mean = (total_decode / total_audio) if total_audio else 0.0
    by_date: dict[str, list[float]] = {}
    for h in hyps:
        by_date.setdefault(h.date, []).append(h.rtf * h.audio_sec)
    audio_by_date: dict[str, float] = {}
    for h in hyps:
        audio_by_date[h.date] = audio_by_date.get(h.date, 0.0) + h.audio_sec
    rtf_by_date = {
        d: (sum(v) / audio_by_date[d]) if audio_by_date.get(d) else 0.0
        for d, v in sorted(by_date.items())
    }
    return {
        "rtf_mean": rtf_mean,
        "total_audio_s": total_audio,
        "total_decode_s": total_decode,
        "s_per_audio_min": (total_decode / (total_audio / 60.0)) if total_audio else 0.0,
        "rtf_by_date": rtf_by_date,
    }


def _jiwer_corpus(refs_by_id: dict[str, str], hyps: list[ChannelHyp]) -> float:
    """Secondary reference: corpus CER under the legacy jiwer normalization (spaces kept)."""
    num = 0.0
    den = 0
    for h in hyps:
        sid = f"{h.date}__{h.stem}__{h.channel}"
        rn = _normalize(refs_by_id.get(sid, ""))
        if not rn:
            continue
        hn = _normalize(h.text)
        num += Levenshtein.distance(rn, hn)
        den += len(rn)
    return (num / den) if den else 0.0


def _write_run_artifacts(target_dir, cfg, run_id, params, effective, opts, note, metrics,
                         running, hyps, refs_by_id) -> None:
    """Write per-run files (config/metrics/per_file) into ``target_dir`` (a staging dir)."""
    target_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "run_id": run_id,
        "note": note,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "search_params": params,                 # what the LLM set (raw intent)
        "effective_params": effective,           # anchor-filled (reproducible)
        "decode_options": asdict(opts),          # full resolved options (frozen included)
        # link to the shared, decode-independent dataset audio profile (built once,
        # reused by every run) instead of duplicating it per run.
        "audio_profile_ref": str(experiments_root() / "audio_profile.json"),
        "env": {
            "cer_backend": cfg.cer_backend,
            "align_supported": cfg.align_supported,
            "device": cfg.device,
            "compute_type": cfg.compute_type,
            "model_path": cfg.model_path,
            "manifest_path": cfg.manifest_path,
        },
    }
    (target_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    (target_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_per_file_tsv(target_dir / "per_file.tsv", running, hyps, refs_by_id)
    _write_segments_tsv(target_dir / "segments.tsv", hyps)


def _write_segments_tsv(path, hyps: list[ChannelHyp]) -> None:
    """Full per-segment diagnostics (record-only; LLM reads the metrics.json aggregates)."""
    cols = ("sample_id", "date", "idx", "start", "end", "dur", "n_chars",
            "char_rate", "logprob", "no_speech_prob")
    lines = ["\t".join(cols)]
    for h in hyps:
        sid = f"{h.date}__{h.stem}__{h.channel}"
        for i, s in enumerate(_segment_rows([h])[sid]):
            lines.append("\t".join([
                sid, h.date, str(i), f"{s['start']:.3f}", f"{s['end']:.3f}",
                f"{s['dur']:.3f}", str(s["n_chars"]), f"{s['char_rate']:.3f}",
                ("" if s["logprob"] is None else f"{s['logprob']:.4f}"),
                f"{s['no_speech_prob']:.4f}",
            ]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _is_committed(run_dir: Path) -> bool:
    """True iff the run dir carries a valid completion marker (fully consistent record)."""
    marker = run_dir / _RECORD_DONE
    if not marker.exists():
        return False
    try:
        return bool(json.loads(marker.read_text(encoding="utf-8")).get("complete"))
    except Exception:  # noqa: BLE001
        return False


def _ledger_run_ids(base: Path) -> set[str]:
    """run_ids already present in the ledger (for idempotent appends). Tolerates torn lines."""
    led = base / "ledger.jsonl"
    if not led.exists():
        return set()
    ids: set[str] = set()
    for line in led.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ids.add(json.loads(line)["run_id"])
        except Exception:  # noqa: BLE001
            continue
    return ids


def _load_recorded(run_dir: Path) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Reconstruct (note, metrics, effective_params) from a promoted run dir's artifacts."""
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    note = config.get("note", metrics.get("note", ""))
    effective = config.get("effective_params", {})
    return note, metrics, effective


def _finalize(base, run_id, note, metrics, effective) -> None:
    """Idempotent finalization of a PROMOTED run: append the ledger line (skipped if the
    run_id is already there), seed the journal, update best.json, and write the completion
    marker LAST. Safe to re-run after a partial finalize — a crash between os.replace and
    the marker leaves a heal-able run dir, never an inconsistent committed record."""
    run_dir = base / run_id
    # compact ledger line (no snippets/SRT) for fast history scans — append once per run_id
    if run_id not in _ledger_run_ids(base):
        ledger_row = {
            "run_id": run_id, "note": note,
            "cer_micro": metrics["cer_micro"], "cer_macro": metrics["cer_macro"],
            "cer_by_date": metrics["cer_by_date"], "cer_dist": metrics["cer_dist"],
            "edit_breakdown": metrics["edit_breakdown"],
            "scorecard": metrics.get("scorecard", {}),
            "rtf_mean": metrics["timing"]["rtf_mean"],
            "jiwer_corpus_ref": metrics["jiwer_corpus_ref"],
            "n_by_date": metrics["n_by_date"],
            "params": effective,
        }
        with (base / "ledger.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(ledger_row, ensure_ascii=False) + "\n")
    # ensure a journal exists so the LLM has a place to write analysis
    journal = base / "journal.md"
    if not journal.exists():
        journal.write_text("# LLM sweep journal\n\n관찰·가설·결정 기록 (체크포인트마다 append).\n",
                           encoding="utf-8")
    _update_best(metrics, effective)
    # marker LAST: only now is the whole record (artifacts + ledger + best) consistent.
    (run_dir / _RECORD_DONE).write_text(
        json.dumps({"complete": True, "cer_micro": metrics["cer_micro"]},
                   ensure_ascii=False, indent=2), encoding="utf-8")


def _reconcile(base: Path) -> None:
    """Heal any promoted-but-unfinalized run dirs (artifacts present, no marker) so the
    ledger/best reflect every real run. Called by --summary; no GPU re-eval."""
    if not base.exists():
        return
    for run_dir in sorted(base.iterdir()):
        if not run_dir.is_dir() or run_dir.name.startswith("."):
            continue
        if _is_committed(run_dir) or not (run_dir / "metrics.json").exists():
            continue
        log.warning("reconciling unfinalized run %s into ledger/best", run_dir.name)
        note, metrics, effective = _load_recorded(run_dir)
        _finalize(base, run_dir.name, note, metrics, effective)


def _write_per_file_tsv(path, running: list[SampleCer], hyps: list[ChannelHyp],
                        refs_by_id: dict[str, str]) -> None:
    cer_by_id = {s.sample_id: s for s in running}
    cols = ("sample_id", "date", "cer", "ref_len_chars", "rtf", "audio_sec", "ref", "hyp")
    lines = ["\t".join(cols)]
    for h in hyps:
        sid = f"{h.date}__{h.stem}__{h.channel}"
        s = cer_by_id.get(sid)
        ref = _WS_TSV.sub(" ", refs_by_id.get(sid, "")).strip()
        hyp = _WS_TSV.sub(" ", h.text or "").strip()
        lines.append("\t".join([
            sid, h.date,
            f"{s.cer:.6f}" if s else "", str(s.ref_len_chars) if s else "",
            f"{h.rtf:.6f}", f"{h.audio_sec:.3f}", ref, hyp,
        ]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sample_id(hyp: ChannelHyp) -> str:
    return f"{hyp.date}__{hyp.stem}__{hyp.channel}"


def _update_best(metrics: dict[str, Any], params: dict[str, Any]) -> None:
    best_path = experiments_dir() / "best.json"
    best_path.parent.mkdir(parents=True, exist_ok=True)
    cur = metrics["cer_micro"]
    prev = None
    prev_run_id = None
    if best_path.exists():
        try:
            prev_obj = json.loads(best_path.read_text(encoding="utf-8"))
            prev = prev_obj.get("cer_micro")
            prev_run_id = prev_obj.get("run_id")
        except Exception:  # noqa: BLE001
            prev = None
    if prev_run_id == metrics.get("run_id"):
        return
    if prev is None:
        best_path.write_text(json.dumps({
            "run_id": metrics["run_id"], "note": metrics["note"],
            "cer_micro": cur, "cer_by_date": metrics["cer_by_date"],
            "params": params,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    threshold = _noise_threshold(experiments_dir())
    delta = float(prev) - float(cur)
    if delta >= threshold:
        best_path.write_text(json.dumps({
            "run_id": metrics["run_id"], "note": metrics["note"],
            "cer_micro": cur, "cer_by_date": metrics["cer_by_date"],
            "params": params,
            "best_update": {
                "previous_cer_micro": prev,
                "delta": delta,
                "threshold": threshold,
                "band": "MEANINGFUL",
            },
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    elif abs(delta) < threshold:
        _append_near_best(metrics, params, prev, delta, threshold)


def _append_near_best(
    metrics: dict[str, Any],
    params: dict[str, Any],
    best_cer: float,
    delta: float,
    threshold: float,
) -> None:
    path = experiments_dir() / "near_best.jsonl"
    run_id = metrics["run_id"]
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                if json.loads(line).get("run_id") == run_id:
                    return
            except Exception:  # noqa: BLE001
                continue
    row = {
        "run_id": run_id,
        "note": metrics.get("note", ""),
        "cer_micro": metrics["cer_micro"],
        "best_cer_micro": best_cer,
        "delta_vs_best": delta,
        "threshold": threshold,
        "band": "NOISE",
        "params": params,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _print_summary() -> int:
    root = experiments_root()
    name = experiment_name()
    base = _experiment_dir(root, name)
    if _use_legacy_default_layout(root, name):
        print("# legacy default layout detected; using root-level experiments/ records")
    _reconcile(base)  # heal any promoted-but-unfinalized runs before reporting
    ledger = base / "ledger.jsonl"
    if not ledger.exists():
        print(f"(no ledger yet at {ledger})")
        return 0
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
    best_micro = _summary_best_micro(base, rows)
    threshold = _noise_threshold(base)
    best_run_id = _summary_best_run_id(base)
    best_per_file = base / best_run_id / "per_file.tsv" if best_run_id else None
    print(f"{'run_id':<10} {'micro':>7} {'dBest':>8} {'band':>10} {'boot':>7} {'exW1':>7} {'trim':>7} "
          f"{'0704':>6} {'0715':>6} {'0813':>6} {'events':>13} {'len':>8} {'sig':>5}  note")
    for r in rows:
        bd = r.get("edit_breakdown", {})
        cbd = r.get("cer_by_date", {})
        sc = r.get("scorecard") or {}
        rb = sc.get("robust_cer") or {}
        ev = sc.get("edit_events") or {}
        length = sc.get("length") or {}
        signals = _signal_summary(sc.get("mode_signals") or {})
        delta = best_micro - float(r["cer_micro"])
        band = "NOISE" if abs(delta) < threshold else "MEANINGFUL"
        exw1 = _fmt_float(rb.get("cer_excl_worst1"), 4)
        trim = _fmt_float(rb.get("cer_trimmed_mean"), 4)
        boot = _paired_boot_summary(best_per_file, base / str(r["run_id"]) / "per_file.tsv")
        events = _event_summary(ev, bd)
        length_s = _length_summary_short(length)
        print(f"{r['run_id']:<10} {r['cer_micro']:>7.4f} {delta:>8.4f} {band:>10} {boot:>7} "
              f"{exw1:>7} {trim:>7} "
              f"{cbd.get('20250704',0):>6.3f} {cbd.get('20250715',0):>6.3f} {cbd.get('20250813',0):>6.3f} "
              f"{events:>13} {length_s:>8} {signals:>5}  {r.get('note','')[:40]}")
    best_path = base / "best.json"
    if best_path.exists():
        b = json.loads(best_path.read_text(encoding="utf-8"))
        print(f"\nBEST: {b['run_id']}  cer_micro={b['cer_micro']:.4f}  by_date={b['cer_by_date']}")
    return 0


def _noise_threshold(base: Path) -> float:
    data = _noise_floor_data(base)
    if not data:
        return 0.0001
    if isinstance(data.get("threshold"), int | float):
        return max(float(data["threshold"]), 0.0001)
    std = data.get("anchor_std")
    if isinstance(std, int | float):
        return max(2.0 * float(std), 0.0001)
    return 0.0001


def _noise_floor_data(base: Path) -> dict[str, Any]:
    env_path = os.environ.get("NOISE_FLOOR_PATH")
    candidates = []
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend([
        base / "noise_floor.json",
        base / "noise_check" / "noise_floor.json",
        base.parent / "noise_check" / "noise_floor.json",
    ])
    for path in candidates:
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(data, dict):
            return data
    return {}


def _summary_best_micro(base: Path, rows: list[dict[str, Any]]) -> float:
    best_path = base / "best.json"
    if best_path.exists():
        try:
            best = json.loads(best_path.read_text(encoding="utf-8"))
            value = best.get("cer_micro")
            if isinstance(value, int | float):
                return float(value)
        except Exception:  # noqa: BLE001
            pass
    return min((float(r["cer_micro"]) for r in rows), default=0.0)


def _summary_best_run_id(base: Path) -> str | None:
    best_path = base / "best.json"
    if not best_path.exists():
        return None
    try:
        best = json.loads(best_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    run_id = best.get("run_id")
    return str(run_id) if run_id else None


def _paired_boot_summary(best_per_file: Path | None, candidate_per_file: Path) -> str:
    if best_per_file is None or not best_per_file.exists() or not candidate_per_file.exists():
        return "-"
    result = paired_bootstrap_from_per_file(best_per_file, candidate_per_file)
    if result is None:
        return "-"
    if abs(result.delta) < 0.00005:
        return "same"
    if not result.significant:
        return "overlap"
    return result.direction


def _fmt_float(value: object, digits: int) -> str:
    if isinstance(value, int | float):
        return f"{float(value):.{digits}f}"
    return "-"


def _event_summary(events: dict[str, Any], breakdown: dict[str, Any]) -> str:
    if events:
        return (
            f"i{events.get('ins_events', 0)}:{events.get('ins_chars', 0)}/"
            f"d{events.get('del_events', 0)}:{events.get('del_chars', 0)}"
        )
    return (
        f"s{breakdown.get('sub_ratio', 0):.0%}/"
        f"d{breakdown.get('del_ratio', 0):.0%}/"
        f"i{breakdown.get('ins_ratio', 0):.0%}"
    )


def _length_summary_short(length: dict[str, Any]) -> str:
    p95 = length.get("p95")
    if isinstance(p95, int | float):
        return f"p95={float(p95):.1f}"
    return "-"


def _signal_summary(signals: dict[str, Any]) -> str:
    out = []
    if signals.get("hallucination_signal"):
        out.append("H")
    if signals.get("drop_signal"):
        out.append("D")
    if signals.get("confusion_signal"):
        out.append("C")
    if signals.get("format_secondary_signal"):
        out.append("F")
    return "".join(out) or "-"


def build_dataset_profile(cfg: Config | None = None, *, rebuild: bool = False) -> dict[str, Any]:
    """Build (or load) the dataset-level audio profile and cache it at the experiments root.

    Decode-independent: this scans every eval-of-record wav ONCE; every run links to the
    cached result via ``config.json.audio_profile_ref``. Returns the profiles dict.
    """
    cfg = cfg or load_config()
    from sweep.build_manifest import read_manifest

    rows = read_manifest(cfg.manifest_path)
    scored = iter_scored_rows(rows)
    items = [(sid, r.wav_path, len(_normalize_judge(ref))) for r, sid, ref in scored]
    cache = experiments_root() / "audio_profile.json"
    if rebuild and cache.exists():
        cache.unlink()
    return _ap.load_or_build(items, cache)


def _print_audio_profile() -> int:
    """Build/load the dataset audio profile, save it, and print a compact report."""
    profiles = build_dataset_profile()
    cache = experiments_root() / "audio_profile.json"
    summ = _audio_summary(profiles)
    print(f"# audio profile: {cache}")
    print(f"# {summ}")
    print(f"{'sample_id':<42} {'dur_s':>7} {'speech%':>7} {'rate':>6} {'run_s':>7}")
    for sid, p in sorted(profiles.items()):
        if not p.get("available"):
            print(f"{sid[:42]:<42} {'(unavailable)':>30}")
            continue
        print(f"{sid[:42]:<42} {p['duration_s']:>7.1f} {p['speech_ratio']*100:>6.1f}% "
              f"{p.get('speech_rate',0):>6.2f} {p['longest_voiced_run_s']:>7.1f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate ONE decoder config (LLM-driven sweep).")
    parser.add_argument("--params-file", help="JSON file: suggest-name params dict")
    parser.add_argument("--run-id", help="label, e.g. iter003 (digits -> trial dir)")
    parser.add_argument("--note", default="", help="rationale for this config (logged to ledger)")
    parser.add_argument("--experiment", help="experiment campaign name (isolated ledger/best/"
                        "journal/runs); default 'default' or $EXPERIMENT_NAME")
    parser.add_argument("--list-experiments", action="store_true",
                        help="list experiment campaigns under the root, then exit")
    parser.add_argument("--audio-profile", action="store_true",
                        help="build/save the dataset audio profile + print report, then exit")
    parser.add_argument("--summary", action="store_true", help="print history table + best, then exit")
    parser.add_argument("--backfill-scorecards", action="store_true",
                        help="backfill scorecard fields in the selected experiment, then exit")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # --experiment selects the campaign for every path resolved below.
    if args.experiment:
        os.environ["EXPERIMENT_NAME"] = args.experiment
    if args.list_experiments:
        names = list_experiments()
        print("\n".join(names) if names else f"(no experiments yet under {experiments_root()})")
        return 0
    if args.audio_profile:
        return _print_audio_profile()
    if args.summary:
        print(f"# experiment: {experiment_name()}  ({experiments_dir()})")
        return _print_summary()
    if args.backfill_scorecards:
        result = backfill_experiment(experiments_dir())
        print(f"# experiment: {experiment_name()}  ({experiments_dir()})")
        print(f"# backfill_scorecards: {result}")
        return 0
    if not (args.params_file and args.run_id):
        parser.error("--params-file and --run-id are required (unless --summary)")

    params = json.loads(Path(args.params_file).read_text(encoding="utf-8"))
    m = evaluate_config(params, run_id=args.run_id, note=args.note)

    bd = m["edit_breakdown"]
    t = m["timing"]
    sc = m["segment_confidence"]
    au = m["audio_summary"]
    print(f"[{m['run_id']}] micro={m['cer_micro']:.4f} macro={m['cer_macro']:.4f}  "
          f"by_date={ {k: round(v,4) for k,v in m['cer_by_date'].items()} }")
    print(f"  dist p50/p90/max={m['cer_dist']['p50']:.3f}/{m['cer_dist']['p90']:.3f}/{m['cer_dist']['max']:.3f}  "
          f"edits s/d/i={bd['sub_ratio']:.2f}/{bd['del_ratio']:.2f}/{bd['ins_ratio']:.2f}")
    print(f"  rtf={t['rtf_mean']:.4f} decode={t['total_decode_s']:.0f}s "
          f"({t['s_per_audio_min']:.3f}s/audio-min)  jiwer_ref={m['jiwer_corpus_ref']:.4f}")
    print(f"  seg logprob p10/p50={sc['logprob_p10']}/{sc['logprob_p50']} "
          f"low_conf={sc['n_low_conf']}/{sc['n_segments']} by_speed={sc['mean_logprob_by_speed']}  "
          f"audio_rate(med/max)={au.get('speech_rate_median')}/{au.get('speech_rate_max')}")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
