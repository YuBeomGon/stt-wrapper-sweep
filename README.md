# stt-wrapper-sweep

순수 STT 디코딩 파이프라인(**LM fusion OFF**)의 Bayesian 하이퍼파라미터 sweep.
전사 엔진은 [`whisper_lm_fusion`](https://github.com/YuBeomGon/whisper-lm-fusion)을 쓰고,
이 repo는 `DecodeOptions`를 Optuna(TPE)로 탐색해 **글자수 가중(micro) CER**을 최소화한다.

- 설계(WHAT/WHY): [`docs/sweep_design.md`](docs/sweep_design.md)
- 구현(HOW): [`docs/implementation_plan.md`](docs/implementation_plan.md)
- 리뷰: [`docs/implementation_review.md`](docs/implementation_review.md)

## 데이터

`_l`(상담사) 채널의 **(wav + label) 페어만** 평가셋에 포함. 매 trial 3개 날짜 전수.

| 출처 | 경로 |
|---|---|
| wav | `~/MyProject/stt/aig/stt-engine/shared/debug/input/AIG_녹취반출_<date>/*_l.wav` |
| label | `~/MyProject/stt/aig/stt-engine/shared/annotations/AIG_녹취반출_<date>/*_l.txt` |

현재 manifest: **36 페어** (0704=11, 0715=12, 0813=13). 경로는 `sweep/config.py`(env override) 소유.

## 환경

```bash
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export DEVICE=cuda COMPUTE_TYPE=float16        # GPU 검증 완료 (RTX 4080 SUPER)
```

> ✅ **stock PyPI `ctranslate2`(CUDA)** 사용 — `get_cuda_device_count()==1` 확인. **LD_PRELOAD 불필요.**
> fusion OFF라 patched CT2 fork가 필요 없으며, stock과 patched는 ABI 비호환이라 **둘 다 설치 금지**
> (stt-wrapper SSOT §4). 이전의 patched-fork LD_PRELOAD 방식은 CPU 빌드라 폐기.
> CER은 **in-process**로 잰다 — 기본 `judge`(evolve/aig judge eval-of-record:
> label turn 번호 제거, punctuation/whitespace 제거 후 char CER). `jiwer`는 legacy reference backend.
> evaluating-cer **HTTP API는 안 씀**(미배포); 도메인 normalize가 더 필요하면 `../evaluating-cer`를
> **라이브러리로** 붙이는 `CER_BACKEND=evaluator_lib`(예정).

## 설치

```bash
pip install -e .
# 엔진(GitHub 정본, 소스 설치 — PyPI 미배포):
git clone https://github.com/YuBeomGon/whisper-lm-fusion.git && cd whisper-lm-fusion
pip install -e ".[ct2]"     # stock PyPI ctranslate2(CUDA) + 디코딩 control surface
```

## 사용법

```bash
# 0) manifest (재)생성 — _l 페어만
python -m sweep.build_manifest

# 1) Step 0 스모크 — 1파일 전사 + RTF + align 지원 확인
python scripts/smoke_step0.py

# 2) sweep 실행 — flat active DecodeOptions space, 2-phase (random 스크리닝 → TPE refine; design §7)
export ALIGN_SUPPORTED=1   # smoke에서 align 지원 확인된 경우만 align 레버 켬

#   Phase 1: 편향 없는 랜덤 스크리닝 (NopPruner=전수평가, 분석용 깨끗한 데이터)
python -m sweep.run_sweep --stage C --sampler random --no-prune --n-trials 50 \
    --study-name phase1_random --study-db sweep/results/phase1_random.db

#   (분석 후 search_space를 좁히고) Phase 2: TPE 정밀 + MedianPruner
python -m sweep.run_sweep --stage C --sampler tpe --n-trials 60 \
    --study-name phase2_tpe --study-db sweep/results/phase2_tpe.db

# 결과는 각 study(SQLite)에 누적 → 중단/재개 자동 (같은 --study-db 재실행)
# 개별 trial exception은 FAIL로 기록하고 study는 계속 진행한다.
#   기타 옵션: --no-warm-start, --seed N, --no-save-trials
```

> 📂 trial별 산출물: `sweep/results/trials/<study_name>/<NNNNN>/`에 `meta.json`(params+metrics) +
> `per_file.tsv`(파일별 ref/hyp/cer/rtf) 저장 → "왜 좋아졌나" 사후 분석용 (`--no-save-trials`로 끔).

주요 env 노브(전체는 `sweep/config.py`):
`DEVICE`, `COMPUTE_TYPE`, `MODEL_PATH`, `MANIFEST_DATES`, `CHANNELS`(기본 `l`),
`CER_BACKEND`(기본 `judge`), `ALIGN_SUPPORTED`(Step0 확인 후 `1`),
`HALLU_MAX`/`REPEAT_MAX`/`CER_TIE_MARGIN`(§6 참고 신호 임계 — **prune 아님**, tie-break/로깅용).

> 💡 비용: 3개 날짜 전수 ≈ 오디오 ~12시간/trial. 측정 RTF≈0.011(4080S/float16) → **~8분/trial** 수준.

## 테스트

```bash
python -m pytest -q
```

## 목적함수 요약 (`docs/sweep_design.md` §6)

- 최적화 = **judge 기준 글자수 가중 micro CER** (날짜별 분리 로깅 → 사후 가중평균).
- 참고 1급 신호 = hallucination·repeat·RTF: **trial을 prune하지 않음**(참고용). 기록만 하고,
  CER 근소차(|ΔCER|≤`CER_TIE_MARGIN`)일 때만 hallu↓→RTF↓ tie-break으로 운영점 선택에 사용.
- prune은 오직 **CER 기반 MedianPruner**(한 trial 내 누적 micro-CER이 중앙값보다 나쁘면 조기 중단)뿐.
  > repeat_rate는 이 콜 데이터에선 decode 파라미터와 무관하게 ~0.68로 거의 일정 → 하드 게이트로 쓰면 전 trial이 탈락하므로 참고용으로만 둔다.
