# Parameters

파라미터 정본은 `sweep/search_space.py`다. 이 문서는 운영자가 볼 요약이다.

## Frozen Base

다음 축은 search surface가 아니다.

- backbone: window/seek/silence/timestamp policy
- `no_speech_threshold`
- first-pass sampling: greedy beam search
- LM fusion: `lm_enabled=False`
- output contract: `return_segments=True`

LLM sweep에서는 `build_options_from_params()`가 frozen base 변경을 reject한다.

## Search Keys

LLM과 Bayesian이 사용하는 key는 `ALLOWED_SEARCH_KEYS == BEST_ANCHOR.keys()`다.
두 경로는 같은 numeric/enum bounds를 공유한다.

| group | keys |
|---|---|
| search | `beam_size`, `nbest_k`, `patience`, `length_penalty` |
| repetition | `repetition_penalty`, `no_repeat_ngram_size` |
| gates | `logprob_threshold`, `compression_ratio_threshold` |
| context | `context_policy`, `max_context_tokens` |
| fallback | `temperature_fallback_idx`, `fallback_sampling_topk` |
| language | `language_policy`, `language_override_prob` |
| script | `suppress_cjk_kana` |
| align | `align_tail_trim`, `align_prob_floor`, `align_min_run` |

## Anchor

현재 anchor:

```json
{
  "beam_size": 5,
  "nbest_k": 5,
  "patience": 2.0,
  "length_penalty": 1.0,
  "repetition_penalty": 1.0,
  "no_repeat_ngram_size": 0,
  "logprob_threshold": -1.0,
  "compression_ratio_threshold": 2.4,
  "context_policy": "confidence_gated",
  "max_context_tokens": 200,
  "temperature_fallback_idx": 2,
  "fallback_sampling_topk": 0,
  "language_policy": "per_window_confident",
  "language_override_prob": 0.7,
  "suppress_cjk_kana": false,
  "align_tail_trim": true,
  "align_prob_floor": 0.3,
  "align_min_run": 8
}
```

## Validation

LLM path는 다음을 reject한다. Bayesian path는 같은 bounds로 Optuna sampling한다.

- unknown key
- wrong type
- enum mismatch
- out-of-range number
- path traversal or duplicate committed `run_id`
- non-judge backend
- expected count mismatch

원칙:

- bool은 JSON bool만 허용한다. `"false"` 문자열은 금지한다.
- invalid config는 clamp하지 않고 reject한다.
- `num_hypotheses`는 실행 가능한 값으로 파생된다:
  `min(beam_size, nbest_k, floor(beam_size * patience))`.
  CT2 backend가 `num_hypotheses > beam_size * patience`를 거부하기 때문이다.
- `align_*`는 `ALIGN_SUPPORTED=1`일 때만 의미가 있다.

## Shared Bounds

| key | domain |
|---|---|
| `beam_size` | int `1..16` |
| `nbest_k` | int `1..16` |
| `patience` | float `0.5..5.0` |
| `length_penalty` | float `0.0..3.0` |
| `repetition_penalty` | float `1.0..3.0` |
| `no_repeat_ngram_size` | int `0..10` |
| `logprob_threshold` | float `-10.0..0.0` |
| `compression_ratio_threshold` | float `1.0..10.0` |
| `context_policy` | `off` or `confidence_gated` |
| `max_context_tokens` | int `0..448` |
| `temperature_fallback_idx` | int `0..3` |
| `fallback_sampling_topk` | int `0..50` |
| `language_policy` | `fixed` or `per_window_confident` |
| `language_override_prob` | float `0.0..1.0` |
| `suppress_cjk_kana` | bool |
| `align_tail_trim` | bool |
| `align_prob_floor` | float `0.0..1.0` |
| `align_min_run` | int `1..100` |

## Domain Priors

보험 상담 `_l` 채널 기준 운영 cue:

| symptom | likely issue | knobs |
|---|---|---|
| substitution 증가 | 빠르고 뭉개지는 발화 | `beam_size`, `temperature_fallback_idx`, `logprob_threshold` |
| deletion 증가 | 출력이 짧거나 gate가 빡빡함 | `length_penalty`, `patience`, `logprob_threshold`, `compression_ratio_threshold` |
| insertion 증가 | 과생성/반복 | `repetition_penalty`, `no_repeat_ngram_size` |
| 특정 날짜만 악화 | dataset slice interaction | 해당 날짜 worst snippet만 짧게 확인 |

주의:

- 약관 읽기 같은 단조 발화는 compression ratio가 높을 수 있다. `compression_ratio_threshold`를 너무 낮추면 정상 발화를 reject할 수 있다.
- 반복 억제 knob는 정상 backchannel, 예를 들어 "네네네"도 해칠 수 있다.
