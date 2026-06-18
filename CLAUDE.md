# stt-wrapper-sweep - agent instructions

Current SSOT index: `docs/SSOT.md`.

Use the operations docs for current behavior:

- Architecture and pipeline: `docs/ops/architecture.md`
- Eval contract and metric: `docs/ops/eval-contract.md`
- Parameters and anchor: `docs/ops/parameters.md`
- LLM sweep: `docs/ops/llm-sweep.md`
- Bayesian sweep: `docs/ops/bayesian-sweep.md`
- Records and sensitive data: `docs/ops/records.md`

## Runtime

- Use anaconda `python3`, not `.venv`.
- Run from repo root so the `sweep` package resolves correctly.
- Eval/sweep env:

```bash
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export DEVICE=cuda COMPUTE_TYPE=float16 ALIGN_SUPPORTED=1 CER_BACKEND=judge
```

## Rules

- Optimize judge `cer_micro`; do not optimize `jiwer`.
- Keep changes inside the search surface in `sweep/search_space.py`.
- Do not read full `per_file.tsv`, `segments.tsv`, or `srt/` while reasoning; use summaries and short `worst_files` snippets.
- `experiments/`, `sweep/results/`, `*.wav`, `*.db`, and `*.log` are sensitive or generated outputs and must not be committed.
- Before committing code changes, run relevant tests and `ruff check`.
