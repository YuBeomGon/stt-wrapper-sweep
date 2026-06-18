# Phase 1 Random Sweep — 중간 진행 보고서

> [!IMPORTANT]
> 이 문서는 과거 random/TPE sweep 진행 보고서다. 현재 운영 정본은 [`../../SSOT.md`](../../SSOT.md)이며,
> LLM/Bayesian sweep 절차, 35-file judge 계약, record layout은 `docs/ops/`를 따른다.

- **작성 시각:** 2026-06-12 14:30 KST
- **스터디:** `phase1_random` (stage C, sampler=random, `--no-prune`)
- **목적함수:** 글자수 가중(micro) **CER 최소화** — LM fusion OFF 순수 디코딩 파이프라인
- **상태:** ⏳ **진행 중** — 보고 시점 스냅샷

---

## 1. 한눈에

| 항목 | 값 |
|---|---|
| 진행도 | **66 / 100 완료** (Trial 0–65), Trial 66 진행 중 |
| 프로세스 | PID `727149` 정상 가동 (경과 약 **21h 09m**) |
| 시작 | 2026-06-11 17:19:55 |
| 마지막 완료 | Trial 65 @ 2026-06-12 14:11:40 |
| **현재 best** | **Trial 48 → CER 0.18939** |
| 평가셋 | `_l`(상담사) 채널 36 페어 (0704=11 / 0715=12 / 0813=13), 매 trial 전수 |
| DB | `sweep/results/phase1_random.db` |
| 로그 | `phase1_random.log` |

> **참고:** 이 단계는 편향 없는 **랜덤 스크리닝**(NopPruner=전수평가)이라 best 자체가 목표가 아니라,
> 이후 Phase 2(TPE refine)에서 search space를 좁히기 위한 **깨끗한 분석용 데이터** 확보가 목적이다.

---

## 2. 분포 통계 (완료된 66 trial)

| 통계 | CER |
|---|---|
| best (min) | **0.18939** |
| worst (max) | 0.23031 |
| mean | 0.20726 |
| median | 0.20612 |
| std (모표준편차) | 0.00934 |
| CER < 0.200 | 15 trial |
| CER < 0.195 | 5 trial |

- 분포가 **0.207 부근에 몰려 있고** 상위권(<0.195)은 5개뿐 → 좋은 조합은 희소.
- best(0.18939)는 mean 대비 약 **−0.018(상대 8.6%)** 우수.

---

## 3. Top 10 Trial

| 순위 | Trial | CER |
|---|---|---|
| 1 | **48** | **0.18939** |
| 2 | 60 | 0.19038 |
| 3 | 65 | 0.19044 |
| 4 | 57 | 0.19392 |
| 5 | 29 | 0.19437 |
| 6 | 55 | 0.19534 |
| 7 | 35 | 0.19578 |
| 8 | 44 | 0.19579 |
| 9 | 38 | 0.19651 |
| 10 | 2 | 0.19712 |

상위권 trial이 후반부(48·57·55·60·65)에 다수 분포 → 단순 우연 분산이지만,
best 갱신 추이는 0.21042(T0) → 0.19712(T2) → **0.18939(T48)**, 이후 17 trial 미갱신.

---

## 4. 현재 best — Trial 48 파라미터 (CER 0.18939)

```text
beam_size                      10
nbest_k                        5
logprob_threshold              -0.9956
compression_ratio_threshold    2.2430
max_context_tokens             200
patience                       1.9087
selection_policy               longer_within_margin
  score_margin                 0.1181
  min_length_ratio_for_longer  1.1032
context_policy                 confidence_gated
fallback_policy                gate_fail
  temperature_fallback_idx     1
  fallback_sampling_topk       5
language_policy                per_window_confident
  language_override_prob       0.6290
suppress_cjk_kana              True
repetition_penalty             1.0
no_repeat_ngram_size           0
use_token_mbr                  False
use_dual_band                  True
  dual_language_low_prob       0.3308
  dual_language_high_prob      0.7107
align_tail_trim                True
  align_prob_floor             0.4501
  align_min_run                6
```

### 상위권 공통 경향 (참고용, 정밀 분석은 Phase 2에서)
- `selection_policy=longer_within_margin` 또는 `axis_aware`가 상위권에 자주 등장.
- `repetition_penalty=1.0`(패널티 없음)이 best 포함 상위에 다수 → 강한 반복 패널티는 불리한 신호.
- `beam_size`는 5–10에 best가 몰림. 15는 시간만 더 들고 우위 불명확.

---

## 5. 타이밍 / ETA

- 약 21시간에 66 trial → 평균 **약 19분/trial**, 단 **편차 큼**(짧으면 ~5–8분, 길면 ~1시간).
  - 디코딩 비용은 `beam_size`·`nbest_k`·`patience`에 크게 좌우됨.
- 남은 **34 trial 예상 소요: 대략 3–6시간** (파라미터 분포 운에 따라 변동).
- `--no-prune`라 모든 trial을 끝까지 완주 → 중도 종료 없음.

---

## 6. 다음 단계

1. **100 trial 완료 대기** → 전체 분포 확정.
2. **Phase 2(TPE refine + MedianPruner)** 진입 전 search space 좁히기:
   - `repetition_penalty` → 1.0 고정 후보.
   - `beam_size` → {5, 10}로 축소 검토.
   - `selection_policy` → `longer_within_margin` / `axis_aware` 중심.
3. best(Trial 48) 근방을 TPE 시드/사전분포로 활용.

---

*이 보고서는 66/100 시점의 중간 스냅샷이며, 완료 후 최종 보고서로 갱신 예정.*
