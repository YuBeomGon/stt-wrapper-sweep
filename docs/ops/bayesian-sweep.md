# Bayesian Sweep

Bayesian sweep은 Optuna가 search space를 샘플링해 여러 trial을 실행하는 운영 방식이다. LLM sweep과 같은 eval/parameter 계약을 사용한다.

공통 계약:

- 평가/metric: [eval-contract.md](eval-contract.md)
- 파라미터: [parameters.md](parameters.md)
- record/sensitive data: [records.md](records.md)

## Driver

구현은 `sweep/run_sweep.py`다.

- sampler: `random` 또는 `tpe`
- pruner: 기본 `MedianPruner`, `--no-prune`이면 `NopPruner`
- storage: SQLite
- warm-start: 기본으로 `BEST_ANCHOR`를 enqueue
- per-trial dumps: 기본 저장, `--no-save-trials`로 비활성화
- search key와 value bounds는 LLM sweep과 동일하다.

`--stage A/B/C`는 현재 flat search space에서는 study label에 가깝다. 과거 A/B/C 그룹 공간과 동일하게 해석하지 않는다.

## Random Screening

편향 없는 screening과 post-hoc 분석에는 random + no-prune을 쓴다.

```bash
/home/jake/anaconda3/bin/python3 -m sweep.run_sweep \
  --stage C \
  --sampler random \
  --no-prune \
  --n-trials 100 \
  --study-name phase1_random \
  --study-db sweep/results/phase1_random/study.db
```

## TPE Refine

좁힌 방향을 exploit할 때 TPE를 쓴다.

```bash
/home/jake/anaconda3/bin/python3 -m sweep.run_sweep \
  --stage C \
  --sampler tpe \
  --n-trials 30 \
  --study-name phase2_tpe \
  --study-db sweep/results/phase2_tpe/study.db
```

## Output

```text
sweep/results/
  <campaign>/
    study.db
    trials/<study_name>/<trial_number>/
      meta.json
      per_file.tsv
```

`meta.json.metrics.scorecard`에는 LLM loop와 같은 record-only scorecard가 들어간다.
Bayesian objective는 계속 `cer_micro` 단일 값이다.

`per_file.tsv`에는 ref/hyp가 들어가므로 민감정보로 취급한다.

## 운영 주의

- `CER_BACKEND=judge`로 실행한다.
- 운영 전 manifest가 [eval-contract.md](eval-contract.md)의 35-file 계약과 맞는지 확인한다.
- random screening에서 clean distribution이 필요하면 `--no-prune`을 사용한다.
- 개별 trial 예외는 Optuna `FAIL`로 기록하고 study는 계속 진행한다. manifest/config 같은
  사전 setup 오류는 계속 abort한다.
- 같은 `--study-db`와 `--study-name`을 다시 쓰면 Optuna가 resume한다.
- search distribution을 바꾼 뒤에는 기존 DB를 재사용하지 않는다. 새 `--study-db`를 쓴다.
- `sweep/results/`는 Git에 올리지 않는다.
