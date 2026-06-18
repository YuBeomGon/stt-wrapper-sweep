# Bayesian Sweep — Implementation Plan (HOW)

> [!IMPORTANT]
> 이 문서는 과거 Bayesian/Optuna 구현 계획 기록이다. 현재 운영 정본은 [`../SSOT.md`](../SSOT.md)이며,
> LLM/Bayesian sweep 실행 절차와 metric 계약은 `docs/ops/`를 따른다.

> 짝 문서: [`sweep_design.md`](sweep_design.md) (WHAT/WHY — 범위·탐색공간·목적함수·단계 전략).
> 이 문서는 **각 Step의 입력·세부 task·산출물·완료조건(DoD)·실패분기·검증**과 **모듈 인터페이스**(시그니처)를 못박는다.
> 상태: impl-plan v1 (2026-06-10). 코드 작성 직전 기준선.

---

## 0. 공통 규약

### 0.1 레포 레이아웃
```
stt-wrapper-sweep/
  docs/{sweep_design.md, implementation_plan.md}
  pyproject.toml                  # 의존성 (Step 1에서 작성)
  sweep/
    __init__.py
    config.py        # env/경로 SSOT (MODEL_PATH, MANIFEST, CER_BACKEND 등)
    engine.py        # load(LoadConfig) 1회 부팅 (fusion off)
    transcribe.py    # DecodeOptions -> l/r hyp + RTF
    cer_client.py    # in-process CER (jiwer 기본 / evaluator_lib 예정) — HTTP API 미사용
    metrics.py       # hallu/repeat/length 등 보조 metric (ct2-runner metrics.py 차용)
    objective.py     # trial 평가: hyp -> CER(글자수 micro + 날짜별) + 보조 -> score
    search_space.py  # trial -> DecodeOptions (그룹 A/B/C 조건부)
    run_sweep.py     # Optuna study (SQLite, MedianPruner, enqueue warm-start)
    build_manifest.py# 3개 날짜 -> manifest.tsv
    data/manifest.tsv
    results/study.db
  tests/             # pytest smoke (각 Step DoD 고정)
  scripts/smoke_step0.py
```

### 0.2 값/환경 SSOT (하드코딩 금지)
- 런타임 env(LD_PRELOAD, `TRANSFORMERS_OFFLINE`, `HF_HUB_OFFLINE`), 모델/CT2 경로 정본 =
  `../ct2-lm-fusion-runner/docs/reference.md` §0–§1. 코드는 `sweep/config.py`에서 **env var로 읽고**,
  기본값만 reference.md 값을 참조한다.
- `sweep/config.py` 가 소유하는 키(전부 env override 가능):

| 키 | 기본값 출처 | 용도 |
|---|---|---|
| `MODEL_PATH` | reference.md §0 CT2 model cache | `load()` model_path |
| `CER_BACKEND` | `jiwer` | CER 측정 백엔드 (`jiwer` / `evaluator_lib`) |
| `MANIFEST_PATH` | `sweep/data/manifest.tsv` | 평가셋 |
| `STUDY_DB` | `sweep/results/study.db` | Optuna storage |
| `DEVICE`/`COMPUTE_TYPE` | `cuda`/`float16` | load |
| `HALLU_PHRASES` | ct2-runner eval_cli 기본 6구 | 환각 탐지 |

### 0.3 검증된 API 계약 (재유도 금지)
```python
import whisper_lm_fusion as wlf
engine = wlf.load(model_path, lm_path=None, backend="ct2",
                  device="cuda", compute_type="float16")   # fusion off = lm_path 미전달
res = engine.transcribe(audio: np.ndarray, sr: int, options: DecodeOptions)
# res.text                         항상
# res.segments: list[Segment]      return_segments=True 시. Segment(text,start,end,logprob,no_speech_prob)
# res.scores / res.nbest           return_scores / return_nbest 시
```
- **RTF 필드 없음** → wall-clock으로 측정: `rtf = elapsed_sec / audio_sec`.
- no_speech/logprob 기반 신호가 필요하므로 **항상 `return_segments=True`** 로 전사.
- fusion OFF: `lm_path` 미전달 + `DecodeOptions.lm_enabled=False`(이중 안전).

---

## Step 0 — 환경/ API 실측 (de-risk, 코드 전 단계)

- **Goal**: install·부팅·전사·align 지원을 실제로 확인해 Step 2~5의 가정을 확정.
- **Inputs**: reference.md env, CT2 model 경로, 임의 1파일(l/r).
- **Tasks**:
  1. `whisper-lm-fusion[ct2]` install (이 환경 conda + LD_PRELOAD). 미설치 wheel이면 reference.md §0의
     patched wheel 경로 사용.
  2. `python -c "import ctranslate2; print('lm_fusion_model_path' in ctranslate2.models.Whisper.generate.__doc__)"`
     로 fork wheel 확인(참고용; 이번엔 fusion off라 필수 아님).
  3. `scripts/smoke_step0.py`: `wlf.load(...)` 부팅 → 1파일 l/r 각각 `transcribe(..., DecodeOptions(return_segments=True))`
     → `text`, `segments[*].no_speech_prob/logprob`, wall-clock RTF 출력.
  4. **align 지원 판정**: `DecodeOptions(align_tail_trim=True, ...)` 로 1회 전사 →
     결과가 off와 달라지는지/예외·경고로 no-op인지 확인.
- **Outputs**: `scripts/smoke_step0.py`, 콘솔 로그(부팅 OK, hyp 샘플, RTF, align 동작 여부).
- **DoD**: 1파일 l/r 전사 텍스트 + per-segment no_speech_prob + RTF가 출력된다. align 지원여부 **명시 기록**.
- **실패분기**:
  - GLIBCXX/`libctranslate2` 로드 실패 → reference.md §1 LD_PRELOAD 강제. 그래도면 patched wheel 재설치.
  - CUDA OOM → `compute_type=int8_float16`로 강등.
  - processor 다운로드 시도 → `processor_local_files_only=True` 확인(offline env).
  - **align no-op** → `sweep_design.md` §5.3 align 행 **sweep 제외** 확정(가짜 차원 방지).
- **검증**: `scripts/smoke_step0.py` 무에러 종료 + 사람이 hyp 1줄 눈으로 확인.

---

## Step 1 — manifest 빌드

- **Goal**: 3개 날짜 전수 (l/r wav, ref txt, date) 목록을 1파일로.
- **Inputs**: `sweep_design.md` §2의 3개 raw 폴더.
- **Tasks**:
  1. `build_manifest.py`: 날짜별 폴더 walk → `<id>_l.wav`/`<id>_r.wav` 와 같은 stem `.txt` 페어링.
  2. ref 없는 wav, wav 없는 ref는 **드롭하되 카운트 로깅**(silent 드롭 금지).
  3. TSV 컬럼: `date  stem  channel  wav_path  ref_path  audio_sec`.
  4. 요약 출력: 날짜별 (파일수, 총 audio_sec).
- **Outputs**: `sweep/data/manifest.tsv`, 빌드 요약 로그.
- **DoD**: 3개 날짜 모두 행이 있고, 페어링 누락이 0 또는 로깅된 사유와 함께 설명됨.
- **실패분기**: 채널 규칙이 l/r 아닌 파일명 → 규칙 확장 + 경고. ref 인코딩/포맷 상이 → Step 3 parser와 정합 확인.
- **검증**: `pytest tests/test_manifest.py` — 행수>0, 컬럼 스키마, audio_sec>0.

---

## Step 2 — engine.py / transcribe.py

- **Goal**: 엔진 1회 부팅(fusion off) + DecodeOptions로 l/r hyp + RTF 생성.
- **Inputs**: `config.py` 값, `DecodeOptions`.
- **Tasks**:
  1. `engine.py`: `build_engine() -> Engine` — `wlf.load(MODEL_PATH, lm_path=None, device, compute_type)`.
     **프로세스당 1회** 부팅(전역/싱글턴). trial마다 재부팅 금지.
  2. `transcribe.py`:
     - `load_wav(path) -> (np.ndarray mono float32, sr)` (soundfile; 필요시 16k 리샘플).
     - `transcribe_one(engine, wav_path, opts) -> ChannelHyp` — `return_segments=True` 강제,
       wall-clock으로 `rtf` 계산.
  3. 한 stem의 l/r 각각 전사 → `ChannelHyp` 2건.
- **Outputs**: `engine.py`, `transcribe.py`, `ChannelHyp` dataclass.
- **DoD**: manifest의 1 stem에 대해 l/r hyp 텍스트 + segments + RTF 반환.
- **실패분기**: OOM→compute_type 강등 / 빈 오디오→`text=""` 반환(엔진이 이미 처리) / sr 불일치→리샘플.
- **검증**: `pytest tests/test_transcribe.py` — 1 stem smoke, `hyp.text` 비어있지 않음, `0 < rtf`.

```python
@dataclass
class ChannelHyp:
    stem: str; date: str; channel: str          # "l"|"r"
    text: str
    segments: list[Segment]                       # no_speech_prob/logprob 포함
    rtf: float; audio_sec: float
```

---

## Step 3 — objective.py (+ cer_client.py, metrics.py)

- **Goal**: hyp 묶음 → **글자수 가중 micro CER + 날짜별 CER** + hallu/RTF 보조 → trial score.
- **Inputs**: `ChannelHyp` 리스트(전 파일), ref txt, `CER_BACKEND`.
- **Tasks**:
  1. `cer_client.py` (**in-process, HTTP API 미사용**):
     - `score(pairs: list[(ref_text, hyp_text, sample_id)]) -> list[SampleCer]`.
     - `CER_BACKEND=jiwer`(기본): char-level `jiwer.cer` + ref char 길이. setup 0.
     - `CER_BACKEND=evaluator_lib`(예정): `../evaluating-cer`를 라이브러리로 install →
       `packages.evaluator.evaluate_manifest`를 **in-process 호출**(도메인 normalize). per-sample `cer`+`ref_len_chars` 추출.
  2. `metrics.py`: `../ct2-lm-fusion-runner/src/ct2_lm_fusion_runner/metrics.py`에서
     `hallucination_phrase_hit_rate`, `repeated_text_rate`, `length_ratio_stats`, `no_speech_hallucination_rate` 차용.
  3. `objective.py`:
     - **글자수 micro CER** = `Σ(cer_i · ref_len_i) / Σ ref_len_i` (전체), 그리고 **날짜별** 동일식.
     - `hallu_rate`(phrase+repeat), `rtf_mean`(가중) 집계.
     - **score 규칙(`sweep_design.md` §6)**: objective=micro CER **단일**. hallu/repeat은 **참고용** —
       임계 초과 시 `flag_note`/user_attr `guardrail_flag`로 **기록만**, trial을 prune하지 않는다
       (이 데이터에선 repeat_rate~0.68 상수라 하드 게이트=전 trial veto). prune은 CER 기반 MedianPruner뿐.
       tie-break(ΔCER≤0.002→hallu↓→RTF↓)는 사후 운영점 선택 단계에서 적용.
- **Outputs**: `cer_client.py`, `metrics.py`, `objective.py`, `TrialResult` dataclass(+ user_attrs로 전부 로깅).
- **DoD**: 작은 manifest(예: 1 날짜 2 stem)로 micro CER + 날짜별 CER + hallu + RTF가 한 번에 산출.
- **실패분기**: `ref_len`=0 표본 제외 / 단순평균 CER 절대 사용 금지 / 알 수 없는 `CER_BACKEND`→에러.
- **검증**: `pytest tests/test_objective.py test_cer_client.py` — 알려진 ref/hyp 쌍으로 micro CER 수식 + jiwer 백엔드 검증.

```python
@dataclass
class SampleCer: sample_id: str; date: str; cer: float; ref_len_chars: int
@dataclass
class TrialResult:
    cer_micro: float
    cer_by_date: dict[str, float]          # {"20250704":.., ...}
    hallu_rate: float; repeat_rate: float
    rtf_mean: float
    n_samples: int; flag_note: str | None   # advisory (참고 표시), prune 안 함
```

---

## Step 4 — search_space.py

- **Goal**: Optuna trial → `DecodeOptions` (그룹별 조건부, `sweep_design.md` §5).
- **Inputs**: `trial`, `stage` ∈ {A,B,C}, 고정 베이스 옵션.
- **Tasks**:
  1. `suggest_group_a(trial) -> dict` : beam/nbest(→`num_hypotheses=min(beam,nbest)`)/patience(beam>1)/
     logprob/no_speech/compression/max_context_tokens.
  2. `suggest_group_b(trial)` : selection_policy(+조건부 score_margin/min_length_ratio)/context_policy/
     fallback_policy(+조건부 temperature_fallback,fallback_sampling_topk)/language_policy(+조건부 override_prob)/
     suppress_cjk_kana.
  3. `suggest_group_c(trial)` : token_mbr/dual_band(+probs)/align_*(**Step 0에서 지원 확인된 경우만 등록**).
  4. `build_options(trial, stage, base) -> DecodeOptions` : 그룹 합성 + `lm_enabled=False`,
     `return_segments=True`, backbone 고정값 주입.
  5. **temperature_fallback** 같은 tuple categorical은 인덱스→tuple 매핑 테이블로.
- **Outputs**: `search_space.py`.
- **DoD**: stage A/B/C 각각에서 유효한 `DecodeOptions`가 조건부 규칙대로 생성(불가능 조합 0).
- **실패분기**: align 미지원인데 등록 시도→가드(`if ALIGN_SUPPORTED`). num_hypotheses>beam→클램프.
- **검증**: `pytest tests/test_search_space.py` — 1000회 샘플링해 조건부 위반/`num_hypotheses≤beam` 불변식.

---

## Step 5 — run_sweep.py

- **Goal**: Optuna study 오케스트레이션 (storage·pruner·warm-start·단계 전이).
- **Inputs**: stage, n_trials, manifest, engine(전역).
- **Tasks**:
  1. `create_study(name, storage=sqlite:///STUDY_DB, sampler=TPESampler, pruner=MedianPruner,
     direction="minimize")` — 중단·재개 지원.
  2. `objective_fn(trial)` : `build_options` → 전 파일 `transcribe_one` (파일/날짜 순차) →
     **순차 중간 누적 CER을 `trial.report()` + `should_prune()`** (MedianPruner 작동) → `TrialResult`,
     보조는 `trial.set_user_attr`.
  3. **warm-start**: `pipeline_control_surface.md` §3 프리셋 A/B/C + 역대 best를 `enqueue_trial`.
  4. **단계 전이(§7.1)**: Stage A 종료 후 **상위 top-k(기본 k=5~8)** 설정을 다음 stage `enqueue_trial`로 시드.
     게이트는 A 최적 근방 좁은 범위로 재오픈. 마지막 joint refine 라운드(~15–20 trial).
  5. CLI: `python -m sweep.run_sweep --stage A --n-trials 40` 등.
- **Outputs**: `run_sweep.py`, `results/study.db`, per-trial JSON 로그.
- **DoD**: `--stage A --n-trials 3` 가 끝까지 돌아 study.db에 trial 3건 + user_attrs 기록.
- **실패분기**: trial 내 예외→해당 trial `fail`(study 유지) / CER이 중앙값보다 크게 나쁘면 MedianPruner가 prune /
  중단 후 재실행 시 storage에서 재개. (hallu/repeat은 prune 사유가 아님 — 참고용)
- **검증**: 스모크 `--n-trials 3` (작은 manifest) 완주 + `optuna` study 로드 확인.

---

## Step 6 — baseline + Stage A→B→C 실행

- **Goal**: 기준선 확정 후 실제 sweep.
- **Tasks**:
  1. **baseline**: default `DecodeOptions`(fusion off)로 전 파일 1회 → micro CER + 날짜별 = **회귀 기준선** 기록.
  2. Stage A ~40 trial → 상위 top-k 추출.
  3. Stage B (top-k 시드 + 게이트 재오픈) 탐색.
  4. Stage C (align은 Step0 결과 따라) + 다목적(CER/RTF) Pareto.
  5. joint refine 라운드.
  6. 운영점 선택: §6 tie-break(ΔCER≤0.002→hallu↓→RTF↓). hallu/repeat은 참고 표시(`guardrail_flag`)로 검토만.
- **Outputs**: stage별 best 설정·CER 표, Pareto 플롯 데이터, 최종 권장 `DecodeOptions`.
- **DoD**: baseline 대비 micro CER 개선 + 날짜별 CER·hallu·RTF가 함께 보고됨.
- **검증**: 최종 best CER을 보고. (도메인 normalize 정합이 필요하면 `CER_BACKEND=evaluator_lib`로 재측정.)

---

## 부록 A. 모듈 인터페이스 요약 (시그니처)

```python
# engine.py
def build_engine(cfg: Config) -> Engine: ...            # load(), 프로세스당 1회

# transcribe.py
def load_wav(path: str) -> tuple[np.ndarray, int]: ...
def transcribe_one(engine: Engine, wav_path: str, date: str, channel: str,
                   opts: DecodeOptions) -> ChannelHyp: ...

# cer_client.py
def score(pairs: list[tuple[str, str, str]]) -> list[SampleCer]: ...   # (ref, hyp, sample_id)

# objective.py
def aggregate(samples: list[SampleCer], hyps: list[ChannelHyp]) -> TrialResult: ...

# search_space.py
def build_options(trial, stage: str, base: DecodeOptions,
                  align_supported: bool) -> DecodeOptions: ...

# run_sweep.py
def run_stage(stage: str, n_trials: int, seeds: list[dict] | None = None) -> StudyReport: ...
```

## 부록 B. 미결정/확인 필요 (코드 중 확정)
- `evaluator_lib` 백엔드 배선 — `../evaluating-cer`를 라이브러리로 install 후 `evaluate_manifest` in-process 호출 (필요해질 때).
- align 지원 여부 — Step 0.
- hallu/repeat **임계값**·tie-break ΔCER 폭 — Stage A 결과 보고 §6대로 조정.
- baseline "default" 정의 — `DecodeOptions()` 기본값 그대로 vs reference.md §3 MVP(iter_013) 설정. (권장: 둘 다 기록)
