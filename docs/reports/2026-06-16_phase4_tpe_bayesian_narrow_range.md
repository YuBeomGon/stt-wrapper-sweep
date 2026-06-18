# 2026-06-16 Phase4 TPE Bayesian Sweep Report

## Summary

- Study: `phase4_tpe`
- DB: `sweep/results/phase4_tpe/study.db`
- Trial artifacts: `sweep/results/phase4_tpe/trials/phase4_tpe/`
- Requested trials: 40
- Completed trials: 21
- Pruned trials: 19
- Best completed trial: trial 0, anchor
- Best `cer_micro`: `0.168775`

Important context: this run used the **previous narrow Bayesian search space**. At the time of this run, Bayesian ranges were narrower than LLM sweep bounds. Therefore this result should not be used as a one-to-one comparison between Bayesian and LLM sweep. After this report, `sweep/search_space.py` was updated so Bayesian and LLM use the same key set and value bounds.

## State Breakdown

| state | count |
|---|---:|
| COMPLETE | 21 |
| PRUNED | 19 |

Most pruned trials stopped very early:

- 17 pruned trials stopped by step 2, meaning after 3 files.
- 2 pruned trials stopped by step 4 or 5.

Pruned values are partial running CER values, not full 35-file CER. They must not be compared with completed trial `cer_micro`.

## Top Completed Trials

| rank | trial | cer_micro | 20250704 | 20250715 | 20250813 | note |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 0 | 0.168775 | 0.107913 | 0.153887 | 0.217623 | anchor |
| 2 | 21 | 0.169469 | 0.107860 | 0.154392 | 0.218924 | close, but worse than anchor |
| 3 | 30 | 0.169520 | 0.108108 | 0.155055 | 0.218203 | close, but worse than anchor |
| 4 | 18 | 0.169704 | 0.108072 | 0.155760 | 0.217937 | close, but worse than anchor |
| 5 | 22 | 0.170080 | 0.108143 | 0.155229 | 0.219465 | worse than anchor |

No completed trial beat the anchor.

## Worst Completed Trials

| trial | cer_micro | 20250704 | 20250715 | 20250813 |
|---:|---:|---:|---:|---:|
| 4 | 0.197148 | 0.133757 | 0.181421 | 0.248265 |
| 3 | 0.186274 | 0.123908 | 0.172081 | 0.235171 |
| 5 | 0.185861 | 0.122509 | 0.170800 | 0.236234 |
| 6 | 0.185124 | 0.116309 | 0.174076 | 0.234050 |
| 1 | 0.184755 | 0.124528 | 0.169702 | 0.233443 |

## Observations

- Anchor remained best.
- Completed trials clustered near `0.169..0.171` after TPE started exploiting anchor-adjacent settings.
- The worst completed trials often turned off context, increased repetition penalties, or used `no_repeat_ngram_size > 0`.
- `repetition_penalty > 1.0` and `no_repeat_ngram_size > 0` looked risky in this run.
- `context_policy=confidence_gated` and `max_context_tokens=200` were strongly represented in top trials.
- `beam_size=5`, `nbest_k=5`, `repetition_penalty=1.0`, `no_repeat_ngram_size=0` remained the most reliable region.

## Parameter Caveat

This run used the old Bayesian range shape:

- `beam_size`: categorical `[1, 5, 10]`
- `nbest_k`: categorical `[1, 3, 5, 8]`
- `patience`: `1.0..2.5`
- `length_penalty`: `0.8..1.2`
- `repetition_penalty`: categorical `[1.0, 1.1, 1.2]`
- `no_repeat_ngram_size`: categorical `[0, 3, 4]`
- `logprob_threshold`: `-1.2..-0.6`
- `compression_ratio_threshold`: `2.2..2.8`
- `max_context_tokens`: categorical `[100, 200]`
- `fallback_sampling_topk`: categorical `[0, 5, 10]`
- `language_override_prob`: `0.6..0.85`
- align bounds were also narrower.

Future Bayesian runs should be considered a new comparable regime because Bayesian now shares the LLM bounds from `docs/ops/parameters.md`.

## Recommendation

For a fair Bayesian-vs-LLM comparison:

1. Start a new Bayesian study DB.
2. Use the updated shared ranges.
3. Prefer `--no-prune` for the first comparison run so every trial gets full 35-file CER.
4. Compare only completed full-eval results against LLM campaign records.
