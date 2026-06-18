# Architecture

`stt-wrapper-sweep`는 `whisper_lm_fusion`의 `DecodeOptions`를 바꿔 judge eval-of-record CER을 낮추는 테스트 하니스다. 엔진 자체를 학습하거나 수정하지 않고, 디코더 옵션만 평가한다.

## 주요 모듈

| module | role |
|---|---|
| `sweep/config.py` | env 기반 runtime config |
| `sweep/build_manifest.py` | wav/ref manifest 생성 |
| `sweep/run_sweep.py` | Bayesian/Optuna sweep driver |
| `sweep/llm_loop.py` | LLM-driven one-config-at-a-time sweep driver |
| `sweep/search_space.py` | frozen base, anchor, search surface |
| `sweep/transcribe.py` | engine transcription wrapper |
| `sweep/cer_client.py` | judge/jiwer CER scoring |
| `sweep/objective.py` | aggregate metrics for Bayesian path |
| `sweep/audio_profile.py` | decode-independent audio diagnostics |

## 공통 파이프라인

1. `sweep/data/manifest.tsv`에서 eval rows를 읽는다.
2. `iter_scored_rows()`가 judge 방식으로 ref를 파싱하고 빈 label을 제외한다.
3. `search_space.py`가 `DecodeOptions`를 만든다.
4. `transcribe_one()`이 각 wav를 전사한다.
5. judge backend가 file CER과 corpus `cer_micro`를 계산한다.
6. driver별 record를 저장한다.

## 두 가지 sweep driver

LLM sweep:

- 구현: `sweep/llm_loop.py`
- 단위: 사람이 고른 config 1개를 full eval
- 산출물: `experiments/<experiment>/<run_id>/`
- 사용 문서: [llm-sweep.md](llm-sweep.md)

Bayesian sweep:

- 구현: `sweep/run_sweep.py`
- 단위: Optuna study가 여러 trial을 실행
- 산출물: `sweep/results/`
- 사용 문서: [bayesian-sweep.md](bayesian-sweep.md)

두 driver는 [eval-contract.md](eval-contract.md)와 [parameters.md](parameters.md)를 공유한다.
