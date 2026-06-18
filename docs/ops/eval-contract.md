# Eval Contract

## 평가셋

평가는 `_l` 상담사 채널의 judge eval-of-record를 기준으로 한다.

| date | scored files |
|---|---:|
| `20250704` | 11 |
| `20250715` | 11 |
| `20250813` | 13 |

총 35개다. manifest 원본에는 더 많은 wav/ref pair가 있을 수 있지만, judge label parsing 후 빈 ref는 제외된다.

데이터셋이 합법적으로 바뀐 경우에만 expected count를 바꾼다.

```bash
export EVAL_EXPECTED_COUNTS="20250704:11,20250715:11,20250813:13"
```

LLM loop는 count를 fail-fast로 강제한다. Bayesian path는 같은 manifest와 `iter_scored_rows()`를 쓰며, 운영 전 manifest가 이 계약과 맞는지 확인해야 한다.

## Metric

운영 metric은 judge backend다.

```bash
export CER_BACKEND=judge
```

judge normalization:

- NFC
- `[INAUDIBLE]` 제거
- 문장부호 제거
- 소문자화
- 모든 공백 제거

primary objective:

```text
cer_micro = sum(edits) / sum(ref_chars)
```

`jiwer_corpus_ref`는 spacing-sensitive secondary reference다. best 판단이나 최적화 objective로 쓰지 않는다.

## Scorecard Diagnostics

`cer_micro`는 계속 유일한 primary objective다. `scorecard`는 record-only 진단 정보이며,
Optuna objective를 바꾸지 않는다. LLM loop의 `best.json` 갱신은 noise floor threshold를
통과한 개선에만 적용한다.

`metrics.json.scorecard`와 Bayesian trial `meta.json.metrics.scorecard`에는 다음 블록이 들어간다.

| block | purpose |
|---|---|
| `robust_cer` | `cer_excl_worst1`, trimmed mean, p50/p90/max로 outlier 영향 확인 |
| `edit_events` | char edit을 연속 event로 collapse해 큰 insertion/deletion 1건과 산발 오류 구분 |
| `length` | hyp/ref 길이 비율, empty/too-short/too-long rate |
| `repeat` | normalized char 4-gram 반복 신호 |
| `hallucination` | known Whisper Korean hallucination phrase hit |
| `format_secondary` | spacing-sensitive secondary CER와 judge CER 차이 |
| `mode_signals` | hallucination/drop/confusion/format 의심 신호 |

`mode_signals`는 휴리스틱이다. LLM이 다음 후보를 고를 때 참고하되, objective나 best 판정 근거로
단독 사용하지 않는다.

## Noise Floor

anchor 3회 측정값은 `experiments/noise_check/noise_floor.json`에 둔다. 기본 threshold는 해당
파일의 `threshold` 값이며, 파일이 없으면 `0.0001`을 fallback으로 쓴다.

LLM loop의 best 갱신 기준:

```text
delta = previous_best_cer_micro - current_cer_micro
threshold = noise_floor.threshold or max(2 * anchor_std, 0.0001)

delta >= threshold => update best.json
abs(delta) < threshold => keep best.json, append near_best.jsonl
```

`NOISE_FLOOR_PATH`로 다른 noise floor 파일을 명시할 수 있다.

## Paired Bootstrap

`--summary`는 best run과 각 run의 `per_file.tsv`를 paired bootstrap으로 비교한다.

```text
delta = best_micro(sampled_files) - candidate_micro(sampled_files)
```

표시값:

| `boot` | meaning |
|---|---|
| `same` | best run 자신 또는 사실상 동일한 delta |
| `overlap` | 95% bootstrap interval이 0을 포함 |
| `better` | candidate가 paired bootstrap 기준 best보다 유의하게 낮은 CER |
| `worse` | candidate가 paired bootstrap 기준 best보다 유의하게 높은 CER |

`band`와 `boot`는 서로 다른 불확실성을 본다. `band`는 anchor 반복으로 본 decode noise,
`boot`는 35파일 표본 구성에 따른 paired uncertainty다. 둘 다 diagnostic이며, best 갱신은
noise floor threshold 기준을 따른다.

## 실행 환경

repo root에서 실행한다. `.venv`가 아니라 anaconda `python3` 환경을 사용한다.

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export DEVICE=cuda
export COMPUTE_TYPE=float16
export ALIGN_SUPPORTED=1
export CER_BACKEND=judge
```

긴 평가 전 최소 확인:

```bash
/home/jake/anaconda3/bin/python3 -m pytest -q
ruff check sweep/ tests/
```

## 금지

- partial eval 결과를 운영 record에 섞지 않는다.
- 날짜 subset 또는 파일 subset을 best 비교에 쓰지 않는다.
- `CER_BACKEND=jiwer` 결과를 운영 best로 기록하지 않는다.
