# Bayesian Sweep — Design (WHAT / WHY)

> [!IMPORTANT]
> 이 문서는 과거 Bayesian/Optuna 설계 기록이다. 현재 운영 정본은 [`../SSOT.md`](../SSOT.md)이며,
> LLM/Bayesian sweep 운영, judge metric, record layout, crash recovery는 `docs/ops/`를 따른다.

> **상태**: design v3 (2026-06-10) · 대상 = **순수 STT 디코딩 파이프라인** (fusion OFF).
> 이 문서는 **무엇을·왜**(범위·탐색공간·목적함수·단계 전략). **어떻게 만드나**(Step별 상세 구현)는
> → [`implementation_plan.md`](implementation_plan.md).
> 전사 엔진 = `whisper_lm_fusion`(pip install) — `LoadConfig`/`DecodeOptions` 2분할 API로
> self-evolve 디코딩 전략을 **sweep 가능한 control surface**로 노출한다.
> sweep 코드는 **이 repo(`stt-wrapper-sweep`)** 에. 데이터·CER 방식은 `../ct2-lm-fusion-runner` 정본.
> control surface 정의: `../stt-wrapper/docs/research/pipeline_control_surface.md`,
> `../stt-wrapper/src/whisper_lm_fusion/config.py`.

---

## 0. 범위

- **튜닝 대상**: 순수 디코딩 control surface (search·gate·selection·fallback·language·align…).
- **제외**: **LM fusion OFF** (`DecodeOptions.lm_enabled=False`). alpha/topk는 이미 sweep 완료 → 손대지 않음.
- **제외**: 0813 holdout / contamination 구분 — 무시. 3개 날짜 전부 평가셋에 포함.
- **backbone**(window/seek/silence/RMS)은 검증됨 → 초기 고정. 나머지 축만 탐색.

## 1. 전제 / 왜 베이지안인가

- 1 eval = **3개 날짜 전체 파일** CT2 GPU 디코딩 = 수십 분~시간. grid 비현실적.
- 통합 공간이 크고 토글이 얽혀 있어, **2-phase**로 간다(§7): Phase 1 **random 스크리닝**(편향 없는 분석),
  Phase 2 **sample-efficient BO(Optuna TPE)** 로 좁힌 공간에서 CER 최저점 탐색.

## 2. 데이터 (3개 날짜 전체 — subset 없음)

매 trial 세 날짜 폴더 **전 파일**을 평가한다(부분 평가 안 함). 집계는 사후에.

| 날짜 | 폴더(raw 후보) |
|---|---|
| 20250704 | `~/MyProject/stt/aig/transcript-prep/data/raw/AIG_녹취반출_20250704` |
| 20250715 | `~/MyProject/stt/aig/transcript-prep/data/raw/AIG_녹취반출_20250715` |
| 20250813 | `~/MyProject/stt/aig/transcript-prep/data/raw/AIG_녹취반출_20250813` |

- 파일명·채널: `<id>_l.wav` / `<id>_r.wav`, 같은 stem `.txt` = 정답. **채널 = 화자 분리**(l/r 따로 전사·평가).
- 경로·모델·env(LD_PRELOAD/offline) 정본 = `../ct2-lm-fusion-runner/docs/reference.md` §0–§1. 복붙 금지, 링크.
- ref/audio 페어링은 `sweep/data/manifest.tsv`로 1회 빌드(§9 Step 1). `date` 컬럼 포함.

> **집계 = 날짜별로 따로 내고 사후 평균.** trial objective는 **전체 글자수 가중(micro) CER** 한 개로
> 최적화하되, **날짜별 CER을 분리 로깅**해 사후에 글자수 가중 평균/비교한다.

## 3. 도구

- **Optuna (TPE sampler)**. mixed type(categorical+continuous), 조건부 공간(define-by-run),
  `MedianPruner`, SQLite storage로 중단·재개·병렬 trial.
- 대안 Ax/BoTorch(GP)는 categorical·조건부가 번거로워 후순위.

## 4. 위치 / 경계 / 통합

`whisper_lm_fusion` 라이브러리는 sweep을 모른다. 엔진은 `load()`로 1회 부팅하고, 매 trial은
`DecodeOptions`만 바꿔 `transcribe()` 호출 → hyp(전사). 평가(ref 비교·CER)는 sweep 책임.
(wrapper는 데이터셋/CER을 명시적으로 제외 — `pipeline_control_surface.md` §4.)

```
stt-wrapper-sweep/            # 이 repo
  docs/sweep_design.md         # 이 문서 (WHAT/WHY)
  docs/implementation_plan.md  # Step별 상세 구현 (HOW)
  sweep/
    engine.py         # whisper_lm_fusion.load(LoadConfig) 1회 부팅 (fusion off)
    search_space.py   # trial -> DecodeOptions (조건부 공간, 그룹별)
    transcribe.py     # engine.transcribe(DecodeOptions) -> hyp (l/r 채널별)
    objective.py      # hyp -> evaluating-cer(HTTP) -> per-sample CER -> 글자수 micro + 날짜별 재집계
    run_sweep.py      # Optuna study (storage, warm-start, pruner)
    data/manifest.tsv # date + l/r wav + ref 목록 (3개 날짜 전체)
    results/study.db
```
의존성: `optuna`, `whisper-lm-fusion[ct2]`, `soundfile`, `jiwer`(기본 CER 백엔드).
CER은 **in-process** (§6.1) — evaluating-cer HTTP API는 안 씀. `evaluator_lib` 백엔드는 `../evaluating-cer` 라이브러리(예정).
- `LoadConfig`(init 1회): `model_path`, `backend="ct2"`, `device`, `compute_type`, **fusion default off**.
- `DecodeOptions`(request): 아래 §5 축을 trial마다 주입.

## 5. 탐색 공간 (whisper_lm_fusion `DecodeOptions` 실측 기준)

이전 plan의 "검증 대기" 노브가 전부 **실재로 노출**됨(`config.py`). 차원이 크므로 **그룹별로 켠다**(§7).
`lm_enabled=False` 고정. backbone(§5.0)은 초기 고정.

### 5.0 고정 (backbone, 초기 탐색 제외)

`window_seconds=30`, `min_advance_seconds=20`, `silence_percentile=20`, `timestamp_resolution=0.02`,
`language="ko"`, `task="transcribe"`.
- `context_policy`·`suppress_cjk_kana`는 **Stage A에선 default 고정**(`confidence_gated` / `True`)하되,
  self-evolve에서 중요한 축이라 **Stage B에서 탐색**한다(§5.2). 완전 고정 아님.

### 5.1 그룹 A — search / gate baseline (먼저)

| 파라미터 | 범위 | 조건 | default |
|---|---|---|---:|
| `beam_size` | {1, 5, 10, 15} | — | 5 |  *(Stage A에서 8에 railed → 10/15까지 확장)*
| `nbest_k` → `num_hypotheses` | {1, 3, 5, 8} | `num_hypotheses = min(beam_size, nbest_k)` | 5 |
| `patience` | [1.0, 2.5] | beam_size>1 | 2.0 |
| `logprob_threshold` | [-1.2, -0.6] | — | -1.0 |
| ~~`no_speech_threshold`~~ | **FROZEN = 0.9** | 탐색 제외 | 0.9 |  *(turbo no-speech prob 부정확, Stage A fANOVA 중요도 ~0.001 → 고정)*
| `compression_ratio_threshold` | [2.2, 2.8] | — | 2.4 |
| `max_context_tokens` | {0, 100, 200} | — | 200 |  *(0 = context off; off-case 유지해 효과 측정)*

**N-best는 핵심 알고리즘**이라 `num_hypotheses`를 독립 knob로 명시한다. `nbest_k`를 샘플링하고
`num_hypotheses = min(beam_size, nbest_k)`로 클램프(beam보다 많은 후보는 불가). default selector는
`axis_aware`(Stage A 고정) — N-best 위 선택 정책 자체는 Stage B에서 탐색(§5.2).

### 5.2 그룹 B — self-evolve strong (A에서 유망 영역 확보 후)

| 파라미터 | 범위 | 조건 |
|---|---|---|
| `selection_policy` | {axis_aware, logprob, longer_within_margin} | — (token_mbr은 Stage C) |
| `score_margin` | [0.05, 0.20] | **selection_policy=longer_within_margin일 때만** |
| `min_length_ratio_for_longer` | [1.0, 1.15] | **selection_policy=longer_within_margin일 때만** |
| `context_policy` | {off, confidence_gated, always} | `always`는 위험 → 후순위(샘플 가중 낮게) |
| `fallback_policy` | {off, gate_fail, low_logprob, degenerate} | — |
| `temperature_fallback` | {(), (0.2,0.4), (0.2,0.4,0.6), (0.0,0.4,0.8)} | fallback_policy≠off |
| `fallback_sampling_topk` | {0, 5, 10} | fallback_policy≠off |
| `language_policy` | {fixed, per_window_confident} | — (dual_band은 Stage C) |
| `language_override_prob` | [0.6, 0.85] | policy≠fixed |
| `suppress_cjk_kana` | {True, False} | 보통 True 고정, ablation용 |

> **selection_policy 정리**: longer-within-margin은 별도 `prefer_longer_within_margin` bool 대신
> `selection_policy="longer_within_margin"`으로 일원화하고, `score_margin`·`min_length_ratio_for_longer`는
> 그때만 켜는 **조건부**로 둔다(라이브러리에 bool/policy가 둘 다 있으나 sweep에선 policy로 통일).

### 5.3 그룹 C — experimental / costly (미세 탐색, 마지막)

| 파라미터 | 범위 | 조건 |
|---|---|---|
| `repetition_penalty` | {1.0, 1.1, 1.2} | — (1.0 = off) |
| `no_repeat_ngram_size` | {0, 3, 4} | — (0 = off) |
| `selection_policy="token_mbr"` | on/off | N-best medoid (비쌈) |
| `language_policy="dual_band"` | on/off | 모호구간 dual decode |
| `dual_language_low_prob` / `dual_language_high_prob` | [0.3,0.5] / [0.6,0.8] | dual_band |
| `align_tail_trim` | {True, False} | backend align posterior 지원 시만 |
| `align_prob_floor` | [0.2, 0.5] | align_tail_trim=True |
| `align_min_run` | {6, 8, 12} | align_tail_trim=True |

> `repetition_penalty`·`no_repeat_ngram_size`는 DecodeOptions에 존재하나 부작용 리스크가 커 **개선보다 위험**
> 후보다. Phase 1에서 off-case 포함해 스크리닝하고, 효과 없으면 Phase 2에서 기본값(1.0 / 0) 고정.

> **align 게이팅(Step 0 필수)**: backend가 align posterior를 못 주면 `align_*`는 no-op(`config.py` 주석).
> 미지원이면 **§5.3 align 행을 sweep에서 제외**한다 — no-op knob를 넣으면 Optuna가 효과 없는 가짜 차원을
> 학습하게 되어 탐색이 낭비됨. Step 0 smoke에서 align 동작을 확인한 뒤에만 포함.

## 6. 목적함수

- **최적화 기준 = CER 단일**: 전체 글자수 가중(micro) CER 최소화 (3개 날짜 전 파일 hyp/ref 모아 char-level).
- **참고용 핵심 신호(상시 1급) = hallucination · repeated text · inference time(RTF)**.
  objective엔 직접 안 넣고, **trial을 prune하지도 않는다**. 매 trial 같이 집계해 **로깅 + 운영점 선택(tie-break)** 에만 쓴다:
  - **prune 아님(중요)**: `hallucination hit rate` / `repeated text rate`가 임계(`HALLU_MAX`/`REPEAT_MAX`)를
    넘으면 `guardrail_flag`로 **표시만** 한다. trial을 죽이지 않는다.
    > 이 데이터(긴 상담사 콜 전사)에서 `repeated text rate`는 decode 파라미터와 무관하게 ~0.68로 거의 일정하다.
    > 하드 가드레일로 쓰면 정상 trial까지 전부 탈락(초기 실측에서 4/4 trial 전부 veto)하므로 **참고용으로만** 둔다.
  - **tie-break**: 상위 후보 CER이 근소차(기본 |ΔCER| ≤ 0.002)면 **hallu↓ → RTF↓** 순으로 우선.
  - **유일한 prune = CER 기반 MedianPruner** (아래 §pruner). 즉 trial을 자르는 건 CER뿐이다.
  - CER 우선 폭(0.002)·참고 임계는 Stage A 결과 보고 조정.
- **날짜별 CER·per-file CER 분산 분리 로깅**(한 파일/한 날짜 과적합 방지, 사후 가중평균용).
- 후반 **다목적** `directions=["minimize CER","minimize RTF"]` → Pareto front에서 운영점 선택(RTF를 정식 축으로 승격).

### 6.1 CER 측정 = in-process (evaluating-cer HTTP API 미사용)

evaluating-cer **서비스 API는 안 띄운다**(미배포). CER은 모두 **in-process**로 잰다 — `CER_BACKEND`로 선택:

- **`jiwer`(기본)** — char-level `jiwer.cer`. 빠르고 setup 0. 지금 sweep은 이걸로 돈다.
  - **정규화 = ct2-lm-fusion-runner `normalize_text` 복제**(도메인 eval-of-record와 일치): 숫자 사이 콤마 제거
    → 연속 공백 단일화 → 양끝 strip. **내부 단일 공백(어절 경계)은 유지**돼 char로 카운트.
  - **불변식**: `cer`과 `ref_len_chars`를 **같은 정규화 텍스트**로 계산한다. 그래야 micro CER =
    `Σ edits / Σ ref_chars`가 정확히 성립(과거엔 cer=공백포함 / ref_len=공백제거로 어긋났음 — 수정됨).
- **`evaluator_lib`(예정)** — 도메인 normalize 정합이 더 필요할 때, `../evaluating-cer`를 **라이브러리로** 설치해
  `packages.evaluator`(`evaluate_manifest`)를 **in-process 호출**. HTTP가 아니라 import. 아직 미배선.
- **집계는 우리가 한다**: 백엔드가 주는 **per-sample `cer` + `ref_len_chars`** 로 → **글자수 가중 micro CER**(전체)
  + **날짜별 CER** 직접 재집계. (단순평균 `cer_mean`은 쓰지 않음.)
- 두 백엔드는 normalize 척도가 다르므로, CER 인용 시 **어느 백엔드인지 함께 기록**한다.

### 6.2 trial별 산출물 (분석용)

각 trial은 `results/trials/<study_name>/<NNNNN>/`에 남긴다 (`--no-save-trials`로 끔):
- `meta.json` — trial 번호, objective value(micro CER), 전체 params, 전체 metrics(user_attrs).
- `per_file.tsv` — 파일별 `sample_id date cer ref_len_chars rtf audio_sec ref hyp`.

→ "왜 이 trial이 좋아졌나"를 사후에 실제 전사문 단위로 분석(스크리닝 핵심).

## 7. 탐색 전략 — 통합 A+B+C, 2-phase (random screening → bayesian refine)

> **방법론 개정(2026-06-11).** 초기엔 그룹 단계(A→B→C)로 차원을 통제하려 했으나, Stage A 실측에서
> (1) 순수 디코딩 노브 중 **CER을 실제로 움직인 건 beam·ctx 둘뿐**(나머지 ~노이즈)이고,
> (2) on/off 토글이 많아 **서로 얽힌(interaction) 공간**임이 드러났다. 이런 "중요 파라미터 소수 +
> 토글 다수 + 얽힘" 구조에선 단계 분할이 오히려 상호작용을 놓치고, 랜덤 스크리닝이 강하다
> (Bergstra & Bengio 2012). 그래서 **A+B+C를 한 공간에서** 보되, sampler를 **2-phase**로 운용한다.

- subset(날짜 일부) 단계는 **두지 않는다** — 매 trial 3개 날짜 전수.
- **단일 통합 공간**(`run_sweep --stage C` = 그룹 A+B+C 동시 suggest, 조건부 define-by-run).

```
Stage 0   설치 + fusion-OFF 전사 smoke + align 지원 확인  → align_supported=YES (2026-06-11)
Phase 1   RandomSampler, NopPruner, ~100 trial.  편향 없는 전수 평가로 깨끗한 데이터 확보.
          (off-case 토글·beam=1 포함) → fANOVA 중요도 / 상관 / 토글별 CER 델타 / 상호작용 분석.
분석      죽은 노브 제거 · 좋은 범위로 축소 · 켤 토글 확정 → Phase 2 공간을 좁힌다.
Phase 2   TPESampler(multivariate, group) + MedianPruner, ~40~60 trial.
          좁힌 공간에서 Phase 1 top-k를 enqueue 시드로 warm-start → 빠른 수렴.
```

### 7.1 왜 random-first 인가 (그리고 pruner를 끄는가)

- **편향 없는 분석**: TPE는 좋은 영역에 표본을 몰아 **importance/correlation을 오염**시킨다.
  스크리닝은 RandomSampler로 균등 샘플 → 깨끗한 효과·상호작용 추정.
- **NopPruner 필수**: pruning은 나쁜 trial을 중간에 잘라 **CER을 부분값**으로 남긴다. 스크리닝의
  목적이 전수 비교이므로 Phase 1은 **prune을 끄고 매 trial 3개 날짜 전수**를 받는다(`--no-prune`).
- **얽힘 보존**: 단계 분할 대신 한 공간에서 보므로 `gate × fallback_policy`, `beam × selection_policy`
  같은 그룹 간 상호작용을 Phase 1이 직접 관측한다.
- **Phase 2 warm-start**: Phase 1 top-k(기본 k=5~8)를 `enqueue_trial`로 시드 → 좋은 영역에서 출발.

## 8. trial별 기록 metric

```
[기준]   CER(global micro), CER(date별: 0704/0715/0813), per-file CER
[참고핵심] hallucination hit rate, repeated text rate, RTF        ← §6 참고용(로깅+tie-break), prune 아님
[보조]   substitution/deletion/insertion ratio, length ratio,
         audio coverage, GPU mem
```
(보조 metric은 `../ct2-lm-fusion-runner/src/ct2_lm_fusion_runner/metrics.py` 재사용 가능.)

## 9. 구현 단계 (개요 — 상세는 implementation_plan.md)

Step별 입력·산출물·완료조건(DoD)·실패분기·세부 task·검증은 → [`implementation_plan.md`](implementation_plan.md).

| Step | 한 줄 | 산출물 |
|---|---|---|
| 0 | install + 엔진 부팅(fusion off) + 1파일 l/r smoke + DecodeOptions/align 실측 | 환경·API 가정 확정 |
| 1 | manifest.tsv 빌드 (3개 날짜 × l/r wav + ref + date 전수) | `sweep/data/manifest.tsv` |
| 2 | engine.py(load 1회) + transcribe.py(DecodeOptions→l/r hyp) | 전사 모듈 |
| 3 | objective.py (hyp→evaluating-cer→글자수 micro + 날짜별 + hallu/RTF) | 평가 모듈 |
| 4 | search_space.py (TPE 조건부 공간, 그룹 A부터) | 탐색공간 |
| 5 | run_sweep.py (Optuna study: SQLite, sampler/pruner 선택, warm-start) | sweep 러너 |
| 6 | Phase 1 random 스크리닝(~100) → 분석 → Phase 2 TPE refine(§7) | sweep 결과 |

## 10. 결론 (한 줄)

Optuna TPE + 조건부 공간(순수 decode/gate/selection/fallback/language, **fusion OFF**) +
3개 날짜 전수 평가(날짜별 분리 로깅 → 사후 글자수 가중평균) + 그룹 A→B→C 단계 탐색 +
프리셋 warm-start + (후반)다목적(CER/RTF). 전사 = `whisper_lm_fusion.transcribe(DecodeOptions)`,
데이터·CER 방식 = `../ct2-lm-fusion-runner`. 본 단계는 계획.
