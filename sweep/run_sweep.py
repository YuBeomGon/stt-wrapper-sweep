"""Optuna study orchestration (storage, pruner, warm-start, stage transition).

- TPESampler + MedianPruner, SQLite storage (resume/parallel).
- objective_fn: build_options -> transcribe all files (sequential per file/date) ->
  report running micro-CER to the pruner -> aggregate -> TrialResult; aux signals go
  to ``trial.set_user_attr``.
- warm-start: control-surface presets + historical bests via ``enqueue_trial``.
- stage transition (§7.1): top-k of the previous stage are enqueued as seeds.

CLI:  python -m sweep.run_sweep --stage C --n-trials 40
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from sweep.build_manifest import ManifestRow, read_manifest
from sweep.cer_client import SampleCer, score
from sweep.config import Config, load_config
from sweep.objective import TrialResult, aggregate, micro_cer
from sweep.search_space import build_options
from sweep.scorecard import build_scorecard
from sweep.transcribe import ChannelHyp

log = logging.getLogger("sweep.run_sweep")


@dataclass
class StudyReport:
    study_name: str
    stage: str
    n_trials: int
    best_value: float | None
    best_params: dict[str, Any]
    top_k_params: list[dict[str, Any]] = field(default_factory=list)


# --- warm-start presets (pipeline_control_surface.md §3 / reference.md §3) ---
# Param dicts in Optuna-suggest-name space (must match search_space suggest keys).
WARM_START_PRESETS: list[dict[str, Any]] = [
    # preset A: best-decoder-like default point on the flat suggest-name surface.
    {
        "beam_size": 5,
        "nbest_k": 5,
        "patience": 2.0,
        "length_penalty": 1.0,
        "repetition_penalty": 1.0,
        "no_repeat_ngram_size": 0,
        "max_length": 448,
        "sampling_topk": 1,
        "suppress_blank": True,
        "suppress_tokens_idx": 0,
        "max_initial_timestamp_index": 50,
        "logprob_threshold": -1.0,
        "no_speech_threshold": 0.9,
        "compression_ratio_threshold": 2.4,
        "temperature_fallback_idx": 2,
        "fallback_sampling_topk": 0,
        "language_policy": "per_window_confident",
        "language_override_prob": 0.7,
        "suppress_cjk_kana": False,
        "context_policy": "confidence_gated",
        "max_context_tokens": 200,
        "align_tail_trim": True,
        "align_prob_floor": 0.3,
        "align_min_run": 8,
        "align_trigger_low_logprob": True,
        "align_trigger_degenerate": True,
    },
    # preset B: wider beam, same conservative policy/gate choices.
    {
        "beam_size": 10,
        "nbest_k": 8,
        "patience": 2.0,
        "length_penalty": 1.0,
        "repetition_penalty": 1.0,
        "no_repeat_ngram_size": 0,
        "max_length": 448,
        "sampling_topk": 1,
        "suppress_blank": True,
        "suppress_tokens_idx": 0,
        "max_initial_timestamp_index": 50,
        "logprob_threshold": -1.0,
        "no_speech_threshold": 0.9,
        "compression_ratio_threshold": 2.4,
        "temperature_fallback_idx": 2,
        "fallback_sampling_topk": 0,
        "language_policy": "per_window_confident",
        "language_override_prob": 0.7,
        "suppress_cjk_kana": False,
        "context_policy": "confidence_gated",
        "max_context_tokens": 200,
        "align_tail_trim": True,
        "align_prob_floor": 0.3,
        "align_min_run": 8,
        "align_trigger_low_logprob": True,
        "align_trigger_degenerate": True,
    },
    # preset C: greedy/fast ablation.
    {
        "beam_size": 1,
        "nbest_k": 1,
        "repetition_penalty": 1.0,
        "no_repeat_ngram_size": 0,
        "max_length": 448,
        "sampling_topk": 1,
        "suppress_blank": True,
        "suppress_tokens_idx": 0,
        "max_initial_timestamp_index": 50,
        "logprob_threshold": -1.0,
        "no_speech_threshold": 0.9,
        "compression_ratio_threshold": 2.4,
        "temperature_fallback_idx": 2,
        "fallback_sampling_topk": 0,
        "language_policy": "per_window_confident",
        "language_override_prob": 0.7,
        "suppress_cjk_kana": False,
        "context_policy": "confidence_gated",
        "max_context_tokens": 200,
        "align_tail_trim": True,
        "align_prob_floor": 0.3,
        "align_min_run": 8,
        "align_trigger_low_logprob": True,
        "align_trigger_degenerate": True,
    },
]


_WS_TSV = re.compile(r"\s+")


def _persist_trial(
    trials_dir: Path,
    trial_number: int,
    params: dict[str, Any],
    result: "TrialResult",
    running: list[SampleCer],
    hyps: list[ChannelHyp],
    refs_by_id: dict[str, str],
    scorecard: dict[str, object] | None = None,
) -> None:
    """Write per-trial params + metrics + per-file (ref/hyp/cer) for post-hoc analysis.

    Best-effort: a write failure is logged but never fails the trial.
    """
    try:
        tdir = trials_dir / f"{trial_number:05d}"
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "meta.json").write_text(
            json.dumps(
                {"trial": trial_number, "value": result.cer_micro,
                 "params": params,
                 "metrics": {**result.as_user_attrs(), "scorecard": scorecard or {}}},
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )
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
                f"{s.cer:.6f}" if s else "",
                str(s.ref_len_chars) if s else "",
                f"{h.rtf:.6f}", f"{h.audio_sec:.3f}", ref, hyp,
            ]))
        (tdir / "per_file.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        log.warning("could not persist trial %d to %s: %s", trial_number, trials_dir, exc)


def _read_ref(path: str) -> str:
    """Parse a turn-structured label file into a single-line reference.

    Matches the judge eval-of-record convention: drop blank lines and digit-only
    turn marker lines, then join utterance lines with a single space.
    """
    try:
        raw = Path(path).read_text(encoding="utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001
        log.warning("could not read ref %s: %s", path, exc)
        return ""
    parts: list[str] = []
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line or line.isdigit():
            continue
        parts.append(line)
    return " ".join(parts)


def iter_scored_rows(
    rows: Sequence[ManifestRow],
) -> list[tuple[ManifestRow, str, str]]:
    """Resolve the judge eval-of-record scored set.

    Empty parsed labels are skipped so Optuna and post-hoc analysis score the same
    file set as the judge harness.
    """
    out: list[tuple[ManifestRow, str, str]] = []
    for row in rows:
        ref_text = _read_ref(row.ref_path)
        if not ref_text.strip():
            continue
        sample_id = f"{row.date}__{row.stem}__{row.channel}"
        out.append((row, sample_id, ref_text))
    return out


def make_objective(
    cfg: Config,
    rows: Sequence[ManifestRow],
    stage: str,
    *,
    engine: Any | None = None,
    transcribe_fn: Callable[..., ChannelHyp] | None = None,
    score_fn: Callable[..., list[SampleCer]] = score,
    trials_dir: Path | None = None,
) -> Callable[[optuna.Trial], float]:
    """Build the Optuna objective.

    ``engine`` / ``transcribe_fn`` are injectable so tests run without a GPU.  When
    ``engine`` is None it is booted lazily on first trial via ``build_engine``.
    """
    if transcribe_fn is None:
        from sweep.transcribe import transcribe_one as transcribe_fn  # type: ignore

    state: dict[str, Any] = {"engine": engine}

    def _engine() -> Any:
        if state["engine"] is None:
            from sweep.engine import build_engine

            state["engine"] = build_engine(cfg)
        return state["engine"]

    def objective(trial: optuna.Trial) -> float:
        opts = build_options(trial, stage, align_supported=cfg.align_supported)
        eng = _engine()

        hyps: list[ChannelHyp] = []
        running: list[SampleCer] = []
        refs_by_id: dict[str, str] = {}

        scored_rows = iter_scored_rows(rows)
        for _row, _sid, _ref in scored_rows:
            refs_by_id[_sid] = _ref

        for step, (row, sample_id, ref_text) in enumerate(scored_rows):
            hyp = transcribe_fn(
                eng, row.wav_path, row.date, row.channel, opts, stem=row.stem
            )
            hyps.append(hyp)

            # incremental CER for pruning: score this one sample now
            sample = score_fn([(ref_text, hyp.text, sample_id)], cfg)
            running.extend(sample)

            trial.report(micro_cer(running), step)
            if trial.should_prune():
                trial.set_user_attr("pruned_reason", f"median_prune@{step}")
                raise optuna.TrialPruned()

        result = aggregate(running, hyps, cfg, refs_by_id=refs_by_id)
        for key, value in result.as_user_attrs().items():
            trial.set_user_attr(key, value)
        hyps_by_id = {_sample_id(h): h.text for h in hyps}
        scorecard = build_scorecard(running, refs_by_id, hyps_by_id)
        trial.set_user_attr("scorecard", scorecard)

        if trials_dir is not None:
            _persist_trial(
                trials_dir, trial.number, dict(trial.params),
                result, running, hyps, refs_by_id, scorecard,
            )

        # NOTE: hallu/repeat are REFERENCE signals only — logged above as
        # user_attrs (and `guardrail_flag`) for post-hoc tie-break, but they NEVER
        # prune a trial.  CER is the sole objective; the MedianPruner above prunes
        # purely on running micro-CER.  (Earlier a hard guardrail vetoed every trial
        # because repeat_rate ~0.68 is a near-constant property of this call data.)
        return result.cer_micro

    return objective


def _sample_id(hyp: ChannelHyp) -> str:
    return f"{hyp.date}__{hyp.stem}__{hyp.channel}"


def create_study(
    cfg: Config,
    stage: str,
    *,
    sampler: str = "tpe",
    prune: bool = True,
    seed: int = 42,
    study_name: str | None = None,
    study_db: str | None = None,
) -> optuna.Study:
    db = study_db or cfg.study_db
    storage = f"sqlite:///{db}"
    Path(db).parent.mkdir(parents=True, exist_ok=True)

    # Phase 1 (screening) = RandomSampler for unbiased coverage -> clean
    # importance/correlation analysis.  Phase 2 (refine) = TPE to exploit.
    if sampler == "random":
        sampler_obj: Any = optuna.samplers.RandomSampler(seed=seed)
    elif sampler == "tpe":
        sampler_obj = TPESampler(seed=seed, multivariate=True, group=True)
    else:
        raise ValueError(f"unknown sampler {sampler!r}; expected 'tpe' or 'random'")

    # NopPruner during random screening: every trial must run the FULL 3-date eval,
    # else pruned trials leave partial CER and corrupt the screening analysis.
    pruner_obj = (
        MedianPruner(n_startup_trials=5, n_warmup_steps=2)
        if prune
        else optuna.pruners.NopPruner()
    )
    return optuna.create_study(
        study_name=study_name or f"stt_sweep_stage_{stage}",
        storage=storage,
        sampler=sampler_obj,
        pruner=pruner_obj,
        direction="minimize",
        load_if_exists=True,
    )


def top_k_params(study: optuna.Study, k: int = 8) -> list[dict[str, Any]]:
    completed = [t for t in study.trials if t.value is not None]
    completed.sort(key=lambda t: t.value)
    return [dict(t.params) for t in completed[:k]]


def run_stage(
    stage: str,
    n_trials: int,
    seeds: list[dict[str, Any]] | None = None,
    cfg: Config | None = None,
    *,
    engine: Any | None = None,
    transcribe_fn: Callable[..., ChannelHyp] | None = None,
    score_fn: Callable[..., list[SampleCer]] = score,
    warm_start: bool = True,
    sampler: str = "tpe",
    prune: bool = True,
    seed: int = 42,
    study_name: str | None = None,
    study_db: str | None = None,
    save_trials: bool = True,
) -> StudyReport:
    """Run one stage of the sweep; returns a :class:`StudyReport`."""
    cfg = cfg or load_config()
    rows = read_manifest(cfg.manifest_path)
    if not rows:
        raise RuntimeError(f"manifest empty: {cfg.manifest_path}")

    study = create_study(
        cfg, stage, sampler=sampler, prune=prune, seed=seed,
        study_name=study_name, study_db=study_db,
    )

    # per-trial hyp/per-file outputs go next to the study DB, namespaced by study
    trials_dir = None
    if save_trials:
        db_path = study_db or cfg.study_db
        trials_dir = Path(db_path).parent / "trials" / study.study_name

    if warm_start and not study.trials:
        for preset in WARM_START_PRESETS:
            study.enqueue_trial(preset, skip_if_exists=True)
    for seed in seeds or []:
        study.enqueue_trial(seed, skip_if_exists=True)

    objective = make_objective(
        cfg, rows, stage, engine=engine, transcribe_fn=transcribe_fn,
        score_fn=score_fn, trials_dir=trials_dir,
    )
    # Individual trial failures should be recorded as FAIL and the study should
    # continue.  Dataset/config setup errors happen before this point and still
    # abort the run.
    study.optimize(objective, n_trials=n_trials, catch=(Exception,))

    best_value = study.best_value if any(t.value is not None for t in study.trials) else None
    best_params = dict(study.best_params) if best_value is not None else {}
    return StudyReport(
        study_name=study.study_name,
        stage=stage,
        n_trials=len(study.trials),
        best_value=best_value,
        best_params=best_params,
        top_k_params=top_k_params(study),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run an STT decode sweep stage.")
    parser.add_argument("--stage", choices=["A", "B", "C"], required=True)
    parser.add_argument("--n-trials", type=int, default=40)
    parser.add_argument("--no-warm-start", action="store_true")
    parser.add_argument(
        "--sampler", choices=["tpe", "random"], default="tpe",
        help="random = Phase 1 screening (unbiased); tpe = Phase 2 refine",
    )
    parser.add_argument(
        "--no-prune", action="store_true",
        help="disable MedianPruner (use NopPruner) — required for clean screening analysis",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--study-name", default=None, help="override study name (e.g. phase1_random)")
    parser.add_argument("--study-db", default=None, help="override SQLite path (separate phases)")
    parser.add_argument(
        "--no-save-trials", action="store_true",
        help="skip per-trial hyp/per-file dumps under results/trials/<study>/",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    report = run_stage(
        args.stage,
        args.n_trials,
        warm_start=not args.no_warm_start,
        sampler=args.sampler,
        prune=not args.no_prune,
        seed=args.seed,
        study_name=args.study_name,
        study_db=args.study_db,
        save_trials=not args.no_save_trials,
    )
    print(f"stage {report.stage}: {report.n_trials} trials, best CER={report.best_value}")
    print(f"best params: {report.best_params}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
