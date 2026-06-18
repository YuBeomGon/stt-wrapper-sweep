# Evaluation Scorecard Implementation Plan

> [!IMPORTANT]
> 이 문서는 평가 보강 구현 전 개발 계획이다. 현재 운영 정본은 [`../SSOT.md`](../SSOT.md)와
> `docs/ops/` 문서를 따른다. 구현이 완료되면 실제 운영 계약은 `docs/ops/eval-contract.md`에
> 반영하고, 이 문서는 설계 기록으로만 둔다.

## 1. 배경

LLM 기반 파라미터 스윕을 20회 이상 수행했지만 `cer_micro` 개선은 미미했다. 현재 평가는
judge eval-of-record와 맞는 단일 primary metric을 유지하고 있으나, 작은 차이가 노이즈인지
실제 개선인지, 어떤 실패모드가 개선/악화됐는지 판단하기 어렵다.

참조한 기존 `~/MyProject/side/evolve/aig` judge는 `corpus_cer`를 primary로 유지하면서도
`length_ratio`, `empty_output_rate`, `repeated_text_rate`, hallucination pattern, runtime,
quality budget, micro-bank 축 보존을 함께 사용했다. wrapper sweep도 primary CER는 유지하되,
의사결정 보조층을 보강한다.

## 2. 목표

- `cer_micro`는 계속 eval-of-record primary objective로 유지한다.
- LLM/Bayesian 결과가 같은 scorecard를 생성하게 한다.
- 작은 CER 차이를 노이즈로 표시할 수 있게 anchor 반복 기반 threshold를 둔다.
- outlier, 길이 붕괴, 반복/환각, edit event를 분리해 다음 파라미터 선택 근거를 만든다.
- 초기 구현은 record-only diagnostic으로 제한한다. best/objective 변경은 scorecard 안정화 후 별도 단계에서 한다.

## 3. 비목표

- judge metric 자체를 바꾸지 않는다.
- mode bucket을 즉시 objective로 사용하지 않는다.
- edit 단위 시간 정렬이나 alignment 기반 정밀 실패모드 분류는 MVP에 포함하지 않는다.
- raw ref/hyp 전문을 LLM 판단 입력으로 늘리지 않는다.

## 4. 구현 단계

실행 체크리스트는 [`evaluation_scorecard_checklist.md`](evaluation_scorecard_checklist.md)에
분리한다. 이 문서는 설계 의도, 단계별 산출물, 적용 순서만 유지한다.

### Step 1. Anchor Noise Floor

Goal: 같은 anchor config를 3회 이상 반복해 현재 decode/eval 환경의 변동 폭을 산출한다.

Inputs:
- 동일한 anchor params
- 동일한 35개 judge eval-of-record 파일
- 각 run의 `metrics.json`, `per_file.tsv`

Outputs:
- `experiments/<name>/noise_floor.json`
- summary에 사용할 `anchor_mean`, `anchor_std`, `anchor_min`, `anchor_max`
- 가능하면 per-date std
- summary에서 best 대비 per-file paired bootstrap diagnostic

DoD:
- 3회 anchor run이 모두 full 35파일 완료
- `cer_micro` 평균/표준편차가 기록됨
- 이후 summary에서 `NOISE` / `MEANINGFUL` 판정에 사용할 threshold가 계산됨

Initial rule:

```text
threshold = max(2 * anchor_std, 0.0001)
abs(delta_vs_best) < threshold => NOISE
delta_vs_best >= threshold => MEANINGFUL
```

주의:
- `~/MyProject/side/evolve/aig/baseline/noise_floor.json`은 과거 stub 기준이라 재사용하지 않는다.
- 같은 35파일의 paired delta bootstrap은 `--summary boot` diagnostic으로 표시한다.

Step 1 측정 완료 (2026-06-16, campaign `noise_check`): anchor σ≈0.000436, 2σ≈0.000873. artifact `experiments/noise_check/noise_floor.json`. 운영용 압축 규칙은 `.claude/skills/llm-sweep/SKILL.md`에 반영(LLM이 추론 시 읽는 위치). 후속: N≥5 재측정, paired bootstrap CI 추가.

### Step 2. Common Scorecard Analyzer

Goal: LLM loop와 Bayesian sweep이 같은 후처리 analyzer를 사용하게 한다.

New module:

```text
sweep/scorecard.py
```

Suggested public API:

```python
def build_scorecard(
    samples: list[SampleCer],
    refs_by_id: dict[str, str],
    hyps_by_id: dict[str, str],
    segments_by_id: dict[str, list[dict[str, object]]] | None = None,
) -> dict[str, object]:
    ...
```

Output schema:

```text
scorecard:
  version
  robust_cer
  edit_events
  length
  repeat
  hallucination
  mode_signals
```

DoD:
- `sweep.llm_loop`가 `metrics.json.scorecard`를 기록
- `sweep.run_sweep`도 trial artifact에 같은 scorecard를 기록
- 기존 `cer_micro`, `cer_by_date`, `edit_breakdown` 필드는 유지

### Step 3. Robust CER Aggregates

Goal: outlier 하나가 전체 판단을 왜곡하는지 바로 보이게 한다.

Fields:

```text
robust_cer:
  cer_micro
  cer_excl_worst1
  cer_trimmed_mean
  cer_p50
  cer_p90
  cer_max
  worst_sample_id
```

Rules:
- `cer_excl_worst1`: per-file CER 최고 파일 하나를 제외하고 micro CER 재계산
- `cer_trimmed_mean`: per-file CER 기준 양끝 1개씩 제거한 평균. 파일 수가 작으면 제거하지 않음
- 기존 `cer_macro`는 남기되 판단 근거로는 `trimmed_mean`을 우선 노출

DoD:
- `02_7031` 같은 outlier가 micro와 robust metric에서 어떻게 보이는지 summary로 확인 가능

### Step 4. Edit Event Collapse

Goal: char-level edit count와 event-level count를 분리한다.

Fields:

```text
edit_events:
  sub_events
  del_events
  ins_events
  sub_chars
  del_chars
  ins_chars
  largest_event:
    sample_id
    kind
    chars
  largest_ins_event
  largest_del_event
```

Rules:
- `rapidfuzz.distance.Levenshtein.editops()` 결과에서 같은 `tag`가 연속되면 하나의 event로 collapse
- `event_count`와 `char_mass`를 모두 기록한다
- 큰 insertion 1건과 작은 insertion 다수를 구분한다

DoD:
- 기존 `edit_breakdown`과 별개로 event 수/최대 event가 기록됨
- LLM summary에 `ins_events/chars`, `largest_event`가 표시됨

### Step 5. Length / Repeat / Hallucination Diagnostics

Goal: evolve/aig judge가 보던 guard metric을 wrapper에도 record-only로 추가한다.

Fields:

```text
length:
  mean
  p05
  p95
  empty_output_rate
  too_short_rate
  too_long_rate

repeat:
  repeated_text_rate
  repeated_files

hallucination:
  pattern_hits_total
  hit_rate
  hit_files
```

Initial constants:

```text
too_short: length_ratio < 0.5
too_long: length_ratio > 2.0
repeat: normalized char 4-gram repeated >= 3 times consecutively
```

Hallucination patterns:
- 먼저 evolve/aig `judge.metrics.HALLUCINATION_PATTERNS`와 동일한 known Whisper Korean pattern을 포팅한다.
- 데이터셋 특화 pattern은 별도 설정으로 빼는 것을 원칙으로 한다.

DoD:
- `length_ratio` 붕괴, empty output, 반복 텍스트, known hallucination phrase가 `metrics.json`에 기록됨
- 이 값들은 initial implementation에서 best 갱신을 막지 않는다

### Step 6. Mode Signals

Goal: 정확한 실패모드 분류가 아니라 다음 행동을 돕는 diagnostic signal을 제공한다.

Fields:

```text
mode_signals:
  hallucination_signal
  drop_signal
  confusion_signal
  format_secondary_signal
```

Initial heuristics:
- `hallucination_signal`: 큰 insertion event, `length_ratio` 높음, repeat/hallucination pattern 있음
- `drop_signal`: 큰 deletion event, `length_ratio` 낮음, empty/too_short 있음
- `confusion_signal`: substitution 비중 높고 `length_ratio`가 정상 근처
- `format_secondary_signal`: judge-normalized CER와 spacing-sensitive secondary metric 차이

주의:
- signal은 label로 쓰지 않는다.
- objective로 쓰지 않는다.
- LLM summary에서 “implicated lever” 후보를 제시하는 데만 사용한다.

DoD:
- scorecard에 mode signal이 있고, LLM summary에서 악화/개선 방향을 읽을 수 있음

### Step 7. Summary Output

Goal: LLM이 숫자 하나를 과해석하지 않도록 `--summary` 출력 포맷을 바꾼다.

Target format:

```text
run_id   micro   delta   band   excl_w1 trim   0704 0715 0813  events        length       signals
iter012  .1684  -.0002  NOISE  .1401   .1510  .108 .154 .218  ins1:131     p95=1.8      halluc+
```

Rules:
- `NOISE`면 다음 후보 설계에서 개선 근거로 쓰지 않는다.
- `excl_worst1`만 좋아지면 outlier 개선으로 해석한다.
- 특정 date만 개선되고 다른 date가 악화되면 guardrail tradeoff로 표시한다.
- large insertion event가 늘면 hallucination/over-generation signal로 본다.

DoD:
- `python -m sweep.llm_loop --summary`가 scorecard compact table을 출력
- 기존 best line은 유지하되 noise band 정보를 함께 출력

### Step 8. Best Update Threshold

Goal: noise floor를 반영해 best 갱신 정책을 개선한다.

Current:

```text
cur < prev => best update
```

Candidate policy:

```text
delta = prev - cur
threshold = max(2 * anchor_std, 0.0001)

if delta >= threshold:
    best update
elif abs(delta) < threshold:
    record as near_best/noise_band
else:
    normal non-best
```

주의:
- Bayesian/LLM 비교를 위해 모든 raw result는 계속 ledger에 남긴다.
- threshold 미만의 근접 결과는 `near_best.jsonl`에 별도로 보존한다.

## 5. Test Plan

Unit tests:
- edit event collapse
- robust CER aggregate
- length ratio stats
- repeated text detection
- hallucination pattern detection
- mode signal heuristic boundaries

Integration tests:
- fake `SampleCer` + fake refs/hyps로 `build_scorecard()` schema 검증
- `llm_loop` metrics에 `scorecard`가 포함되는지 검증
- `run_sweep` trial artifact에 scorecard가 포함되는지 검증
- 기존 `cer_micro`와 `best.json` 동작이 scorecard 추가로 변하지 않는지 검증

Manual verification:
- anchor 3회 결과로 `noise_floor.json` 생성
- 기존 phase4_tpe 상위/하위 trial 몇 개를 scorecard로 backfill해 해석이 좋아지는지 확인

## 6. Rollout Plan

1. `sweep/scorecard.py`와 unit tests 추가
2. LLM loop `metrics.json`에 record-only scorecard 추가
3. `--summary` compact output 확장
4. Bayesian trial artifact에도 같은 scorecard 추가
5. anchor 3회 결과로 `noise_floor.json` 생성
6. LLM/Bayesian 운영 문서에 scorecard 읽는 법 반영
7. best update threshold와 `near_best.jsonl` 운영 확인

## 7. Risk and Mitigation

| risk | mitigation |
|---|---|
| 휴리스틱 mode signal 오분류 | objective에 쓰지 않고 record-only로 시작 |
| metric field 증가로 LLM 입력 과다 | summary는 compact aggregate만 출력, raw ref/hyp는 record-only 유지 |
| 과거 run과 schema 불일치 | 새 `scorecard.version` 필드 추가, old metrics는 optional 처리 |
| best 갱신 정책 변경으로 비교 단절 | threshold 적용은 별도 단계, raw ledger는 계속 유지 |
| 민감정보 노출 | aggregate는 `metrics.json`, 상세 ref/hyp/event snippet은 record-only 파일에만 저장 |

## 8. Decision

Step 1-8을 구현 범위로 둔다. Best update threshold는 anchor noise 결과를 기준으로 적용한다.

진척 관리는 [`evaluation_scorecard_checklist.md`](evaluation_scorecard_checklist.md)를 따른다.
