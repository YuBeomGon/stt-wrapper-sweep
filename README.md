# stt-wrapper-sweep

`whisper_lm_fusion`의 `DecodeOptions`를 바꿔 judge eval-of-record `cer_micro`를 낮추는 sweep/test harness다.

현재 운영 문서 색인은 [docs/SSOT.md](docs/SSOT.md) 하나만 사용한다.

## What This Runs

- LLM sweep: LLM/사람이 config 1개를 제안하면 하니스가 full eval 1회를 실행한다.
- Bayesian sweep: Optuna random/TPE가 search space를 샘플링해 여러 trial을 실행한다.
- 두 방식 모두 같은 평가 계약과 파라미터 계약을 사용한다.

## Operating Docs

- 구조/파이프라인: [docs/ops/architecture.md](docs/ops/architecture.md)
- 평가 계약/metric: [docs/ops/eval-contract.md](docs/ops/eval-contract.md)
- 파라미터/anchor: [docs/ops/parameters.md](docs/ops/parameters.md)
- LLM sweep: [docs/ops/llm-sweep.md](docs/ops/llm-sweep.md)
- Bayesian sweep: [docs/ops/bayesian-sweep.md](docs/ops/bayesian-sweep.md)
- records/recovery/민감정보: [docs/ops/records.md](docs/ops/records.md)

과거 개발 문서는 `docs/dev/` 아래에 보관한다. 현재 운영 기준으로 쓰지 않는다.

## Environment

repo root에서 anaconda `python3`로 실행한다. `.venv`를 쓰지 않는다.

```bash
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export DEVICE=cuda COMPUTE_TYPE=float16 ALIGN_SUPPORTED=1 CER_BACKEND=judge
```

## LLM Sweep

```bash
/home/jake/anaconda3/bin/python3 -m sweep.llm_loop --list-experiments
/home/jake/anaconda3/bin/python3 -m sweep.llm_loop --experiment <name> --summary
```

Run one config:

```bash
/home/jake/anaconda3/bin/python3 -m sweep.llm_loop \
  --experiment <name> \
  --params-file /tmp/iterNNN.json \
  --run-id iterNNN \
  --note "<why this config>"
```

Long runs should be backgrounded. See [docs/ops/llm-sweep.md](docs/ops/llm-sweep.md).

## Bayesian Sweep

Random screening:

```bash
/home/jake/anaconda3/bin/python3 -m sweep.run_sweep \
  --stage C --sampler random --no-prune --n-trials 100 \
  --study-name phase1_random \
  --study-db sweep/results/phase1_random/study.db
```

TPE refine:

```bash
/home/jake/anaconda3/bin/python3 -m sweep.run_sweep \
  --stage C --sampler tpe --n-trials 30 \
  --study-name phase2_tpe \
  --study-db sweep/results/phase2_tpe/study.db
```

See [docs/ops/bayesian-sweep.md](docs/ops/bayesian-sweep.md).

## Verification

```bash
/home/jake/anaconda3/bin/python3 -m pytest -q
ruff check sweep/ tests/
```

## Sensitive Data

Do not commit `experiments/`, `sweep/results/`, `*.wav`, `*.db`, or `*.log`.
`per_file.tsv`, `segments.tsv`, and `srt/` are record-only outputs and may contain sensitive transcript data.
