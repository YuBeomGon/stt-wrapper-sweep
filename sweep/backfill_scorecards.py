"""
sweep/backfill_scorecards.py
Backfill record-only scorecards from existing per_file artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from sweep.cer_client import SampleCer
from sweep.scorecard import build_scorecard


def scorecard_from_per_file(path: Path) -> dict[str, object]:
    """Build a scorecard from a `per_file.tsv` artifact."""
    samples: list[SampleCer] = []
    refs_by_id: dict[str, str] = {}
    hyps_by_id: dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            sid = row.get("sample_id", "")
            if not sid:
                continue
            ref_len = _int(row.get("ref_len_chars"))
            samples.append(
                SampleCer(
                    sample_id=sid,
                    date=row.get("date") or sid.split("__", 1)[0],
                    cer=_float(row.get("cer")),
                    ref_len_chars=ref_len,
                )
            )
            refs_by_id[sid] = row.get("ref", "")
            hyps_by_id[sid] = row.get("hyp", "")
    return build_scorecard(samples, refs_by_id, hyps_by_id)


def backfill_run_dir(run_dir: Path) -> bool:
    """Add `metrics.json.scorecard` for one LLM run dir. Returns True if changed."""
    metrics_path = Path(run_dir) / "metrics.json"
    per_file_path = Path(run_dir) / "per_file.tsv"
    if not metrics_path.exists() or not per_file_path.exists():
        return False
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if metrics.get("scorecard"):
        return False
    metrics["scorecard"] = scorecard_from_per_file(per_file_path)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return True


def backfill_experiment(base: Path) -> dict[str, int]:
    """Backfill all run dirs under one LLM experiment and refresh ledger scorecards."""
    base = Path(base)
    runs_changed = 0
    for run_dir in sorted(base.iterdir()) if base.exists() else []:
        if run_dir.is_dir() and not run_dir.name.startswith("."):
            runs_changed += int(backfill_run_dir(run_dir))
    ledger_changed = int(_refresh_ledger_scorecards(base))
    return {"runs_changed": runs_changed, "ledger_changed": ledger_changed}


def backfill_trial_dir(trial_dir: Path) -> bool:
    """Add `meta.json.metrics.scorecard` for one Bayesian trial dir."""
    meta_path = Path(trial_dir) / "meta.json"
    per_file_path = Path(trial_dir) / "per_file.tsv"
    if not meta_path.exists() or not per_file_path.exists():
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    metrics = meta.setdefault("metrics", {})
    if metrics.get("scorecard"):
        return False
    metrics["scorecard"] = scorecard_from_per_file(per_file_path)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return True


def backfill_trials_root(root: Path) -> dict[str, int]:
    """Backfill every `meta.json`/`per_file.tsv` pair below a trials root."""
    root = Path(root)
    changed = 0
    scanned = 0
    for meta_path in sorted(root.rglob("meta.json")) if root.exists() else []:
        scanned += 1
        changed += int(backfill_trial_dir(meta_path.parent))
    return {"trials_scanned": scanned, "trials_changed": changed}


def _refresh_ledger_scorecards(base: Path) -> bool:
    ledger_path = base / "ledger.jsonl"
    if not ledger_path.exists():
        return False
    rows: list[dict[str, Any]] = []
    changed = False
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("scorecard"):
            scorecard = _scorecard_for_run(base, str(row.get("run_id", "")))
            if scorecard:
                row["scorecard"] = scorecard
                changed = True
        rows.append(row)
    if changed:
        ledger_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
    return changed


def _scorecard_for_run(base: Path, run_id: str) -> dict[str, object] | None:
    metrics_path = base / run_id / "metrics.json"
    if not metrics_path.exists():
        return None
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    scorecard = metrics.get("scorecard")
    return scorecard if isinstance(scorecard, dict) else None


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backfill scorecards from per_file artifacts.")
    parser.add_argument("--experiment-dir", action="append", default=[], help="LLM experiment dir")
    parser.add_argument("--trials-root", action="append", default=[], help="Bayesian trials root")
    args = parser.parse_args(argv)

    for path in args.experiment_dir:
        result = backfill_experiment(Path(path))
        print(f"experiment {path}: {result}")
    for path in args.trials_root:
        result = backfill_trials_root(Path(path))
        print(f"trials {path}: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
