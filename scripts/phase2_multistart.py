"""Phase 2 — multi-start TPE refine (avoid optimizer lock-in / concern (a)).

Strategy
--------
Instead of one long TPE study (which can over-commit to a single basin), run N
*independent* short TPE studies ("bundles").  Each bundle:
  - gets its OWN random seed -> a different random init region (5 startup trials),
  - then runs TPE for the remaining trials (exploit that basin).
Across bundles this is random-restart + local Bayesian search: global coverage
from the restarts, local refinement from TPE.  Bundles share NO trial history.

Engine is booted ONCE per process (engine._ENGINE global) and reused across every
bundle/trial, so this MUST run as a single process (not N subprocesses, which would
reload the model each time).

Time budget
-----------
beam is restricted to the fast bucket via STT_BEAM_CHOICES (default "1,5" here).
A wall-clock budget (--max-hours) stops launching new bundles once the remaining
time can't fit another bundle, guaranteeing the run lands inside the budget.

Defaults: 17 bundles x 30 trials = 510, n_startup=5, beam in {1,5}, budget 66h.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

# allow `python scripts/phase2_multistart.py` from anywhere: put repo root on path
# (the `sweep` package is not pip-installed for this interpreter; it lives at ./sweep)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logger = logging.getLogger("phase2_multistart")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundles", type=int, default=17, help="number of independent TPE studies")
    p.add_argument("--n-trials", type=int, default=30, help="trials per bundle")
    p.add_argument("--n-startup", type=int, default=5, help="random startup trials per bundle before TPE")
    p.add_argument("--base-seed", type=int, default=1000, help="bundle i uses seed = base-seed + i")
    p.add_argument("--stage", default="C")
    p.add_argument("--beam", default="1,5", help="beam_size choices -> STT_BEAM_CHOICES")
    p.add_argument("--prune", action="store_true", help="enable MedianPruner (default: full eval, no prune)")
    p.add_argument("--max-hours", type=float, default=66.0, help="wall-clock budget; stop launching past it")
    p.add_argument("--out-dir", default="sweep/results/phase2")
    p.add_argument("--db-name", default="phase2_multistart.db")
    p.add_argument("--tag", default="phase2", help="study-name prefix -> <tag>_bNN")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    # beam restriction is read by search_space._beam_choices() at suggest time.
    os.environ["STT_BEAM_CHOICES"] = args.beam
    logger.info("STT_BEAM_CHOICES=%s  ALIGN_SUPPORTED=%s", args.beam, os.environ.get("ALIGN_SUPPORTED"))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = str(out_dir / args.db_name)
    summary_path = out_dir / f"{args.tag}_summary.json"

    # import after env is set; boot engine ONCE up front (clean single load).
    from sweep.config import load_config
    from sweep.engine import build_engine
    from sweep.run_sweep import run_stage

    cfg = load_config()
    logger.info("booting engine once (model=%s, device=%s)...", cfg.model_path, cfg.device)
    build_engine(cfg)
    logger.info("engine ready.")

    budget_s = args.max_hours * 3600.0
    t0 = time.monotonic()
    est_bundle_s = args.n_trials * 8.5 * 60.0  # conservative first estimate (~8.5 min/trial)

    results: list[dict] = []
    global_best = {"value": None, "params": None, "study": None}

    for i in range(args.bundles):
        elapsed = time.monotonic() - t0
        if i > 0 and elapsed + est_bundle_s > budget_s:
            logger.warning(
                "STOP: %.1fh elapsed + ~%.1fh next bundle > %.1fh budget. ran %d/%d bundles.",
                elapsed / 3600, est_bundle_s / 3600, args.max_hours, i, args.bundles,
            )
            break

        seed = args.base_seed + i
        study_name = f"{args.tag}_b{i:02d}"
        logger.info(
            "=== bundle %d/%d  study=%s seed=%d  (%.1fh/%.0fh elapsed) ===",
            i + 1, args.bundles, study_name, seed, elapsed / 3600, args.max_hours,
        )
        b_start = time.monotonic()
        report = run_stage(
            args.stage,
            args.n_trials,
            cfg=cfg,
            warm_start=False,
            sampler="tpe",
            prune=args.prune,
            seed=seed,
            n_startup_trials=args.n_startup,
            study_name=study_name,
            study_db=db_path,
        )
        b_dur = time.monotonic() - b_start
        # rolling estimate for the budget guard
        est_bundle_s = 0.5 * est_bundle_s + 0.5 * b_dur

        row = {
            "bundle": i,
            "study": study_name,
            "seed": seed,
            "best_value": report.best_value,
            "best_params": report.best_params,
            "n_trials": report.n_trials,
            "minutes": round(b_dur / 60, 1),
        }
        results.append(row)
        if report.best_value is not None and (
            global_best["value"] is None or report.best_value < global_best["value"]
        ):
            global_best = {"value": report.best_value, "params": report.best_params, "study": study_name}

        logger.info(
            "bundle %d done in %.1fm  best=%.5f  | GLOBAL best=%.5f (%s)",
            i, b_dur / 60, report.best_value if report.best_value is not None else float("nan"),
            global_best["value"] if global_best["value"] is not None else float("nan"),
            global_best["study"],
        )
        # write summary incrementally so progress is inspectable mid-run
        summary_path.write_text(json.dumps(
            {
                "tag": args.tag,
                "db": db_path,
                "beam": args.beam,
                "prune": args.prune,
                "n_startup": args.n_startup,
                "elapsed_hours": round((time.monotonic() - t0) / 3600, 2),
                "global_best": global_best,
                "bundles": results,
            },
            ensure_ascii=False, indent=2,
        ))

    total_h = (time.monotonic() - t0) / 3600
    logger.info("=== DONE: %d bundles, %.2fh total ===", len(results), total_h)
    logger.info("GLOBAL BEST CER=%s  study=%s", global_best["value"], global_best["study"])
    logger.info("best params: %s", global_best["params"])
    logger.info("summary -> %s", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
