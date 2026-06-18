# Evaluation Scorecard Checklist

> [!IMPORTANT]
> 이 문서는 [`evaluation_scorecard_plan.md`](evaluation_scorecard_plan.md)의 실행 체크리스트다.
> 운영 정본은 구현 완료 후 `docs/ops/eval-contract.md`에 반영한다.

## Step 1. Anchor Noise Floor

- [x] anchor params를 고정한다.
- [x] 같은 35파일 eval-of-record로 anchor를 3회 이상 실행한다.
- [x] 각 run의 `metrics.json`과 `per_file.tsv`가 완주 산출물인지 확인한다.
- [x] `anchor_mean`, `anchor_std`, `anchor_min`, `anchor_max`를 산출한다.
- [x] 가능하면 date별 std를 산출한다.
- [x] 가능하면 per-file paired delta/bootstrap 통계를 산출한다.
- [x] `experiments/<name>/noise_floor.json`에 기록한다.
- [x] summary에서 사용할 threshold를 계산한다.

## Step 2. Common Scorecard Analyzer

- [x] `sweep/scorecard.py`를 추가한다.
- [x] `build_scorecard()` public API를 정의한다.
- [x] `scorecard.version` 필드를 둔다.
- [x] 기존 `cer_micro`, `cer_by_date`, `edit_breakdown` 필드는 유지한다.
- [x] LLM loop가 `metrics.json.scorecard`를 기록하게 한다.
- [x] Bayesian trial artifact도 같은 scorecard를 기록하게 한다.

## Step 3. Robust CER Aggregates

- [x] `cer_micro`를 scorecard에도 복사한다.
- [x] `cer_excl_worst1`를 계산한다.
- [x] `cer_trimmed_mean`을 계산한다.
- [x] `cer_p50`, `cer_p90`, `cer_max`를 계산한다.
- [x] `worst_sample_id`를 기록한다.
- [x] outlier 1개가 있는 fixture로 robust metric을 검증한다.

## Step 4. Edit Event Collapse

- [x] `Levenshtein.editops()` 기반 event collapse 함수를 추가한다.
- [x] 연속된 같은 edit tag를 하나의 event로 묶는다.
- [x] `sub_events`, `del_events`, `ins_events`를 기록한다.
- [x] `sub_chars`, `del_chars`, `ins_chars`를 기록한다.
- [x] `largest_event`, `largest_ins_event`, `largest_del_event`를 기록한다.
- [x] 큰 insertion 1건과 작은 insertion 다수 fixture를 분리 검증한다.

## Step 5. Length / Repeat / Hallucination

- [x] `length_ratio` mean/p05/p95를 계산한다.
- [x] `empty_output_rate`를 계산한다.
- [x] `too_short_rate`, `too_long_rate`를 계산한다.
- [x] normalized char 4-gram 반복 탐지를 추가한다.
- [x] `repeated_text_rate`, `repeated_files`를 기록한다.
- [x] evolve/aig hallucination pattern을 포팅한다.
- [x] `pattern_hits_total`, `hit_rate`, `hit_files`를 기록한다.
- [ ] pattern은 가능하면 설정으로 분리할 수 있게 둔다.

## Step 6. Mode Signals

- [x] `hallucination_signal` 휴리스틱을 추가한다.
- [x] `drop_signal` 휴리스틱을 추가한다.
- [x] `confusion_signal` 휴리스틱을 추가한다.
- [x] `format_secondary_signal`은 secondary metric 기반으로 분리한다.
- [x] mode signal이 objective나 best update에 쓰이지 않도록 확인한다.

## Step 7. Summary Output

- [x] `--summary`에 `delta`와 `band`를 추가한다.
- [x] `NOISE` / `MEANINGFUL` 표시를 추가한다.
- [x] best 대비 paired bootstrap `boot` 표시를 추가한다.
- [x] `excl_worst1`, `trimmed_mean`을 compact하게 표시한다.
- [x] date별 CER은 기존처럼 유지한다.
- [x] event 요약을 한 칸에 표시한다.
- [x] length/signals 요약을 한 칸에 표시한다.
- [x] old metrics만 있는 run도 summary가 깨지지 않게 optional 처리한다.

## Step 8. Optional Best Update Threshold

- [x] scorecard와 noise floor를 충분히 관찰한다.
- [x] `cur < prev` 정책을 유지할지 threshold 정책으로 바꿀지 결정한다.
- [x] threshold 정책 적용 시 raw ledger 기록은 그대로 유지한다.
- [x] threshold 미만 개선은 `near_best` 또는 `noise_band`로 기록한다.
- [x] LLM/Bayesian 비교 문서에 best update 정책을 명시한다.

## Verification

- [x] `pytest tests/test_scorecard.py -q`
- [x] `pytest tests/test_llm_loop.py tests/test_run_sweep.py -q`
- [x] `pytest tests/test_backfill_scorecards.py -q`
- [x] `ruff check sweep tests`
- [x] anchor 3회 결과로 `noise_floor.json` 생성 확인
- [x] 기존 phase4_tpe 상위/하위 trial 일부를 scorecard로 backfill해 해석 확인
