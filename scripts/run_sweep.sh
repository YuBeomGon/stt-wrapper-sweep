#!/usr/bin/env bash
# best→TPE sweep on the judge CER metric (eval-of-record).
#
# trial 0 = the verified best decoder (best_phase3_013) enqueued as warm-start
# anchor; remaining trials are TPE exploration.  CER = judge corpus_cer
# (evolve/aig judge: NFC + drop [INAUDIBLE] + strip punctuation + lowercase +
# strip ALL whitespace; refs parsed with turn-number lines dropped).  Anchor
# reproduces ~0.108/0.155/0.219 (0704/0715/0813).
#
# Usage:
#   scripts/run_sweep.sh                 # 20 trials, study=phase3_judge_tpe
#   scripts/run_sweep.sh 30              # 30 trials
#   scripts/run_sweep.sh 30 my_study     # 30 trials, custom study name
#   N_TRIALS=20 STUDY=foo scripts/run_sweep.sh
#
# Resume: re-run with the SAME study name/db — Optuna appends to the SQLite store.
# Runs in the FOREGROUND (logs to stdout). For background: append ' &' or use nohup.
set -euo pipefail

cd "$(dirname "$0")/.."

N_TRIALS="${1:-${N_TRIALS:-20}}"
STUDY="${2:-${STUDY:-phase3_judge_tpe}}"
DB="sweep/results/${STUDY}/phase3.db"

# offline + GPU + align + judge metric. Use python3 (anaconda: has optuna/torch),
# NOT .venv (no optuna). Override any of these by exporting before calling.
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export DEVICE="${DEVICE:-cuda}"
export COMPUTE_TYPE="${COMPUTE_TYPE:-float16}"
export ALIGN_SUPPORTED="${ALIGN_SUPPORTED:-1}"
export CER_BACKEND="${CER_BACKEND:-judge}"

echo "sweep: study=${STUDY} n_trials=${N_TRIALS} db=${DB} CER_BACKEND=${CER_BACKEND}"
exec python3 -m sweep.run_sweep \
  --stage A --sampler tpe --no-prune \
  --n-trials "${N_TRIALS}" \
  --study-name "${STUDY}" \
  --study-db "${DB}"
