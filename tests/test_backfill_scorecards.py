"""tests/test_backfill_scorecards.py
Backfill scorecard artifacts from existing per_file files.
"""

from __future__ import annotations

import json

from sweep.backfill_scorecards import backfill_experiment, backfill_trials_root


def _per_file_text() -> str:
    return "\n".join([
        "sample_id\tdate\tcer\tref_len_chars\trtf\taudio_sec\tref\thyp",
        "d__a__l\td\t0.000000\t4\t0.1\t1.0\t가나다라\t가나다라",
        "d__b__l\td\t7.500000\t4\t0.1\t1.0\t가나다라\t가나다라하하하하하하하하하하하하하하하하하하하하하하하하하하하하하하",
        "",
    ])


def test_backfills_llm_run_metrics_and_ledger(tmp_path):
    base = tmp_path / "exp"
    run = base / "iter000"
    run.mkdir(parents=True)
    (run / "per_file.tsv").write_text(_per_file_text(), encoding="utf-8")
    (run / "metrics.json").write_text(
        json.dumps({"run_id": "iter000", "cer_micro": 1.0}, ensure_ascii=False),
        encoding="utf-8",
    )
    (base / "ledger.jsonl").write_text(
        json.dumps({"run_id": "iter000", "cer_micro": 1.0}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    result = backfill_experiment(base)

    assert result == {"runs_changed": 1, "ledger_changed": 1}
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    ledger = json.loads((base / "ledger.jsonl").read_text(encoding="utf-8"))
    assert metrics["scorecard"]["version"] == 1
    assert ledger["scorecard"]["version"] == 1
    assert metrics["scorecard"]["edit_events"]["ins_events"] == 1


def test_backfills_bayesian_trial_meta(tmp_path):
    trial = tmp_path / "trials" / "study" / "00000"
    trial.mkdir(parents=True)
    (trial / "per_file.tsv").write_text(_per_file_text(), encoding="utf-8")
    (trial / "meta.json").write_text(
        json.dumps({"trial": 0, "metrics": {"cer_micro": 1.0}}, ensure_ascii=False),
        encoding="utf-8",
    )

    result = backfill_trials_root(tmp_path / "trials")

    assert result == {"trials_scanned": 1, "trials_changed": 1}
    meta = json.loads((trial / "meta.json").read_text(encoding="utf-8"))
    assert meta["metrics"]["scorecard"]["version"] == 1
