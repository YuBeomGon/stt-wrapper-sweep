---
name: llm-sweep
description: Use when running the LLM-driven decoder sweep for stt-wrapper-sweep. The LLM proposes one config at a time and the harness evaluates it on the judge metric.
---

# LLM-driven decoder sweep

Read `docs/SSOT.md` first, then use `docs/ops/llm-sweep.md` for the operating procedure.

Hard rules:

- Search params only: `ALLOWED_SEARCH_KEYS` / `BEST_ANCHOR` keys.
- Metric is judge only: `CER_BACKEND=judge`, objective is `cer_micro`.
- Full eval only: 35 files, 11/11/13 unless `EVAL_EXPECTED_COUNTS` intentionally changes.
- One config per run.
- Never read full `per_file.tsv`, `segments.tsv`, or `srt/`.
- Noise floor (anchor×3, 2026-06-16): `cer_micro` σ≈0.0004, 2σ≈0.0009. Treat |Δ`cer_micro`| < ~0.0009 vs best as NOISE — do not claim a knob win below it. Source = temperature-fallback sampling (`temperature_fallback_idx=0` ⇒ deterministic). Detail: `experiments/noise_check/noise_floor.json`.

Common commands:

```bash
/home/jake/anaconda3/bin/python3 -m sweep.llm_loop --list-experiments
/home/jake/anaconda3/bin/python3 -m sweep.llm_loop --experiment <name> --summary

/home/jake/anaconda3/bin/python3 -m sweep.llm_loop \
  --experiment <name> \
  --params-file /tmp/iterNNN.json \
  --run-id iterNNN \
  --note "<why this config>"
```

Use `metrics.json` aggregates and short `worst_files` snippets only when needed. `segments.tsv` and SRT are record-only.

## Background eval (notify on completion — no interval polling)

Full evals run in the background (~9–18 min). Do **not** interval-poll with `ScheduleWakeup`; that burns tokens re-billing context across many wake cycles. Instead let the harness notify you when the run finishes:

- Launch the eval as a **harness-tracked background task** (`Bash` with `run_in_background: true`). The harness re-invokes you with a task notification when it exits — that is your only wake signal.
- Do nothing in between. Emit no status lines, no polling, no `ScheduleWakeup`.
- On the completion notification: read only the result line `[<run_id>] micro=` from the task output. If it shows a Traceback/Error, report briefly, fix, relaunch.
- If clean: analyze the result, then launch the next config (again as a background task).
- Stop when the target run count is reached or the user says stop; then print `--summary`.
- Keep ALL responses terse — conversation length is the dominant token cost.
