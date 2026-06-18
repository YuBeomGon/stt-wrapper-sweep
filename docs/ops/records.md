# Records And Sensitive Data

## LLM Sweep Records

LLM sweep 산출물은 `experiments/` 아래 experiment 단위로 둔다.

```text
experiments/
  audio_profile.json
  <experiment>/
    ledger.jsonl
    best.json
    near_best.jsonl
    journal.md
    <run_id>/
      config.json
      metrics.json
      per_file.tsv
      segments.tsv
      srt/<sample_id>.srt
      record_status.json
```

`EXPERIMENTS_DIR`로 root를 바꿀 수 있다. `--experiment` 또는 `EXPERIMENT_NAME`으로 campaign을 고른다.
`near_best.jsonl`은 noise threshold 미만의 근접 결과를 보존한다. `best.json`은 threshold 이상
개선일 때만 갱신된다.

namespace 도입 전 root-level `experiments/ledger.jsonl` 기록이 있고 `experiments/default/ledger.jsonl`이 없으면, 기본 `default` experiment는 기존 root-level 기록을 계속 사용한다.

## LLM Crash Recovery

하니스는 먼저 active experiment의 `.staging-<run_id>`에 artifact를 쓰고, 성공하면 `<experiment>/<run_id>`로 promote한다. 그 다음 ledger, journal, best를 finalize하고 마지막에 `record_status.json`을 쓴다.

| state | meaning | action |
|---|---|---|
| no run dir | 아직 실행 안 됨 또는 pre-promote 실패 | 같은 `run_id` 재시도 가능 |
| run dir + no `metrics.json` | 깨진 leftover | 하니스가 삭제 후 재시도 |
| run dir + `metrics.json` + no marker | promote 후 finalize 실패 | 같은 `run_id` 재실행 또는 `--summary`로 reconcile |
| run dir + marker | committed run | 같은 `run_id` 재사용 금지 |

`--summary`는 read-only가 아니다. unfinalized run을 발견하면 ledger/best/marker를 복구한다.
`--backfill-scorecards`도 read-only가 아니다. 기존 `metrics.json`과 `ledger.jsonl`에
scorecard 필드를 채운다.

## Audio Profile

`audio_profile.json`은 decode-independent cache다. sample id, wav path, wav size/mtime, ref char count가 바뀌면 자동 재빌드된다.

비활성화:

```bash
export AUDIO_PROFILE=0
```

수동 빌드:

```bash
/home/jake/anaconda3/bin/python3 -m sweep.llm_loop --audio-profile
```

## Bayesian Records

Bayesian sweep 산출물은 `sweep/results/` 아래 둔다.

```text
sweep/results/
  <campaign>/
    study.db
    trials/<study_name>/<trial_number>/
      meta.json
      per_file.tsv
```

기존 trial artifact는 다음 명령으로 scorecard를 채울 수 있다.

```bash
/home/jake/anaconda3/bin/python3 -m sweep.backfill_scorecards \
  --trials-root sweep/results/<campaign>/trials
```

## 민감정보

보험 상담 전사와 SRT는 민감정보다.

Git에 올리지 않는다:

- `experiments/`
- `sweep/results/`
- `*.wav`
- `*.db`
- `*.log`

외부 반출 전 확인:

```bash
git ls-files experiments sweep/results
git status --ignored --short experiments sweep/results
```

과거 커밋에 들어간 민감 산출물은 untrack만으로 history에서 사라지지 않는다. 공개 push 이력이 있으면 `git filter-repo` 같은 history rewrite가 필요하다.
