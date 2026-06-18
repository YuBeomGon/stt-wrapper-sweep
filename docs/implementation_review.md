# Implementation Review — Bayesian STT Decode Sweep

> Historical note: this review predates the judge-backend and stale-axis cleanup.
> Current runnable search space is defined in `sweep/search_space.py` and summarized
> in `docs/sweep_design.md`. Removed legacy axes include `selection_policy`,
> `fallback_policy`, `token_mbr`, and `dual_band`.

- **Date**: 2026-06-10
- **Reviewer**: independent subagent (code review)
- **Scope**: `sweep/` package, `tests/`, `scripts/smoke_step0.py`, `pyproject.toml`, reviewed against
  `docs/implementation_plan.md` (HOW) and `docs/sweep_design.md` (WHAT/WHY), and verified against the
  real upstream sources: `whisper_lm_fusion` (`../stt-wrapper/src/whisper_lm_fusion/`),
  `evaluating-cer` (`../evaluating-cer/apps/api` + `packages/evaluator`), and ct2-runner
  (`../ct2-lm-fusion-runner/src/ct2_lm_fusion_runner/metrics.py`).
- **Test result (run by reviewer)**: `python -m pytest -q` → **36 passed, 4 warnings in ~6s**
  (30 `def test_` functions; 6 extra items from A/B/C parametrization in `test_search_space.py`).
  The 4 warnings are Optuna `ExperimentalWarning` for `multivariate`/`group` TPE args (benign).

---

## Verdict

**Sound to proceed to Step 6 after clearing the noted blockers.** The objective math, the
evaluating-cer HTTP contract, the conditional search space, and the Optuna orchestration are
correct and verified 1:1 against the real upstream code. The blockers are environmental/data, not
logic: (1) the sweep has never executed a single real GPU transcription or a single real HTTP call
(every test mocks both), (2) the manifest covers only **12 paired rows on 2 of 3 dates — 20250813 is
empty**, violating the "3 dates, full set" requirement, and (3) `align_supported` defaults off and
Step 0's align probe has not been run against real backend output. Fix the data gap and run one real
end-to-end Stage-A smoke (1–2 trials, real engine + real CER service) before the production sweep.

---

## Findings

| # | severity | area | file:line | issue | recommendation |
|---|---|---|---|---|---|
| 1 | **blocker** | data / spec | `sweep/data/manifest.tsv:1-13` | Manifest has only **12 data rows across 2 dates**; **20250813 has zero rows**. design §2 and impl Step 1 DoD require "3 dates, full set, no subset." This silently makes the whole sweep a 2-date sweep and `cer_by_date["20250813"]` will never exist. | Re-run `build_manifest` against the real 0813 data (or confirm with human why 0813 is unavailable). Add a Step-1 assertion that every configured date produced ≥1 row, or fail loudly. |
| 2 | **blocker** | env | `pyproject.toml:13`, `sweep/engine.py:33-39` | No real boot/transcribe has been exercised — implementer flagged CUDA-only blocked / CPU wheel. `device="cuda"`, `compute_type="float16"` defaults will fail on a CPU-only box. Step 0 DoD ("1-file l/r transcribe + RTF + align verdict") is unverified. | Run `scripts/smoke_step0.py` on the real GPU host before Step 6; record the align verdict and set `ALIGN_SUPPORTED` accordingly. Document the int8_float16 OOM fallback path actually works. |
| 3 | **blocker** | objective / integration | `sweep/run_sweep.py:133`, `sweep/cer_client.py` | The full objective→CER HTTP path has **never run against the real service** (all tests inject `_fake_score`). Contract is verified by reading source but not by a live call. | Run one real Stage-A smoke (`--n-trials 1`, real `score`) against a live `evaluating-cer` and confirm `sampleId`/`refLenChars`/`cer` round-trip and `cer_micro` ≈ service `weightedCer`. |
| 4 | major | objective efficiency | `sweep/run_sweep.py:123-133` | CER is scored **one HTTP run per file** (a full `POST /api/runs` + `evaluate_directory` per sample) to feed the pruner. For N files that is N separate run dirs/round-trips per trial, not the single batched run design §6.1 assumed. Correctness is fine (per-sample CER is independent) but it multiplies service load and disk artifacts. | Acceptable for pruning granularity, but consider batching the final aggregate score in one call, or document the N-runs-per-trial cost. At minimum confirm the service tolerates thousands of tiny runs. |
| 5 | major | search space | `sweep/search_space.py:99-106` | When `fallback_policy != "off"`, `temperature_fallback_idx` can select index 0 = `()` (empty). The real engine `_decode.should_fallback` returns False if `temperature_fallback` is empty (`_decode.py:216`), so the trial sets a fallback policy that is a **silent no-op**. design §5.2 does list `()` as a temp option, so not invalid, but it wastes a dimension and confounds TPE attribution of `fallback_policy`. | Either drop `()` from `_TEMP_FALLBACKS` when `fallback_policy != "off"`, or only sample `fallback_policy` together with a non-empty temp set. |
| 6 | minor | search space | `sweep/search_space.py:126-127,129` | In Stage C, group B runs first and sets `selection_policy`/`language_policy`, then group C may override them to `token_mbr`/`dual_band`. The overridden group-B params (e.g. `score_margin`, `language_override_prob`) remain set but inert. Harmless to the engine, but TPE sees correlated-but-dead params. | Acceptable; optionally gate the group-B policy suggestion off when the corresponding group-C toggle is on, to keep the space clean. |
| 7 | minor | robustness | `sweep/run_sweep.py:131,137-139` | A guardrail breach (hallucination/repeat over threshold) is reported only in the final `aggregate`, but per-file `trial.report()` uses raw running micro-CER. A hallucinating trial with artificially-low CER can survive the median pruner and only get dropped at the end via `TrialPruned`. That is the intended design (§6 "low CER bought by hallucination" is caught), and it IS caught — but note the wasted full-file compute. | Fine as designed. Optionally compute a cheap running hallu-rate and prune mid-trial too. |
| 8 | minor | tests | `tests/test_cer_client.py:100-101,108-109` | `test_raises_when_no_fallback` / `test_offline_fallback` patch `requests.post` with `lambda **k:` while the real call passes `url` **positionally** (`cer_client.py:111`). The lambda would raise `TypeError` on binding rather than the intended `ConnectionError`, but both are caught by the broad `except Exception`, so the test still passes — for the wrong reason. It does not actually exercise a network-error path with the real call signature. | Change the fake to `lambda url, **k:` (or `*a, **k`) so it accepts the positional arg and raises the intended error, proving the retry/fallback branch on a realistic failure. |
| 9 | minor | config | `sweep/config.py:102` | `dates_env.replace("|", "|")` is a no-op (replaces `|` with `|`). Dead/confusing code. | Remove the `.replace(...)`; just `_split(dates_env)`. |
| 10 | minor | robustness | `sweep/run_sweep.py:81-86` | `_read_ref` swallows read errors and returns `""`. An empty ref → `ref_len_chars == 0` → excluded by `micro_cer`, so a file with an unreadable/empty ref silently drops from the objective with only a `log.warning`. Could mask data problems during a long sweep. | Count and surface dropped-ref samples in the trial `user_attrs` (e.g. `n_ref_empty`) so they are visible per trial, not just in logs. |
| 11 | nit | smoke | `scripts/smoke_step0.py:95` | Align probe reads `engine._backend._model` (private, may not exist) for an informational `align_attr` flag. It is guarded by `getattr(...,None)`/`hasattr`, so it cannot crash, but the printed `align_attr` may be misleading vs the real `output_changed` signal (which is the authoritative one). | Lean on `output_changed` as the verdict (already done); drop or caveat the `_model.align` introspection. |
| 12 | nit | objective | `sweep/objective.py:108-115` | `no_speech_hallucination_rate` / `length_ratio_stats` are only computed when `refs_by_id` is passed; `aggregate()` called without it (as in several tests) silently reports `0.0`. In `run_sweep` refs are always passed, so production is fine. | None required; just be aware the aux metrics are 0 in any direct `aggregate(...)` call without refs. |

---

## What's correct (do not re-check)

- **Objective math is correct and matches the service's own scale.** `objective.micro_cer`
  (`objective.py:59-68`) computes `Σ(cer·ref_len)/Σ ref_len`, excludes `ref_len<=0`, and per-date
  uses the same formula (`_by_date`, `objective.py:71-75`). This is *identical* to the service's
  `weightedCer` (`evaluating-cer/.../artifact_service.py:851-852`), so in-loop ranking and final
  cited CER are on the same scale (design §6.1). The unweighted `cer_mean` is correctly never used.
  Char-weighting is asserted in `test_objective.py:22-30`.
- **evaluating-cer HTTP contract is matched exactly.** `POST /api/runs` is multipart
  `refFiles[]`/`hypFiles[]` + form options (`runs.py:38-61`), runs **synchronously** and returns
  `{runId,status,artifactRoot}` with status already `succeeded` (`run_service.py:634-667`) — the
  client's comment and flow (`cer_client.py:110-124`) are right. Results are read from
  `GET /runs/{runId}/results` paginated, fields `sampleId,cer,refLenChars` in **camelCase**
  (`schemas/runs.py:135-146`) — the client reads exactly those keys (`cer_client.py:136-138`).
  Stem matching is by `path.stem` with `sample_id == stem` (`matching.py:15,35-44`,
  `evaluator/__init__.py:54`), and the client's `date__stem__channel` filename encoding guarantees a
  unique stem per sample, so the `by_id` lookup is sound.
- **whisper_lm_fusion API conformance: every swept field is a real `DecodeOptions` knob.** Verified
  against `config.py:79-159`: `beam_size, num_hypotheses, patience, logprob_threshold,
  no_speech_threshold, compression_ratio_threshold, max_context_tokens, selection_policy,
  score_margin, min_length_ratio_for_longer, context_policy, fallback_policy, temperature_fallback,
  fallback_sampling_topk, language_policy, language_override_prob, suppress_cjk_kana,
  dual_language_low_prob, dual_language_high_prob, align_tail_trim, align_prob_floor, align_min_run`
  all exist with the assumed names/types. No phantom fields. `load()` signature and
  `transcribe(audio, sr, options)` match (`engine.py:288-294,397-411`); `TranscriptionResult.text`
  always present, `segments` populated under `return_segments=True`, `Segment` has
  `no_speech_prob`/`logprob` (`results.py:14-21`). The "no RTF field → wall-clock" assumption holds.
- **The longer-within-margin policy-unification is valid.** The engine honors
  `selection_policy=="longer_within_margin"` directly (`_decode.py:162-169`), so the sweep correctly
  drives it via `selection_policy` and leaves `prefer_longer_within_margin` at its base default.
- **Conditional search-space invariants hold.** `num_hypotheses = min(beam,nbest)` with a final
  re-clamp (`search_space.py:63,170-172`); `patience` only when `beam>1`; margin params only for
  `longer_within_margin`; fallback temps/topk only when `fallback_policy!="off"`; override-prob only
  when `language_policy!="fixed"`; dual-band probs only for dual_band; **align registered only when
  `align_supported`** (no fake dimension when unsupported — design §5.3). All enforced and asserted
  over 1000 random samples (`test_search_space.py`), including `align` off-when-unsupported and
  on-when-supported.
- **vendored `metrics.py` matches ct2-runner 1:1.** `repeated_text_rate`, `length_ratio_stats`,
  `hallucination_phrase_hit_rate`, `no_speech_hallucination_rate` are byte-for-byte equivalent to
  `ct2_lm_fusion_runner/metrics.py:85-135` (diff confirmed); jiwer-dependent functions correctly
  not vendored.
- **Optuna orchestration is correct.** TPESampler + MedianPruner + SQLite with `load_if_exists`
  resume (`run_sweep.py:154-164`, proven by `test_resume_from_storage`); per-file
  `trial.report()`+`should_prune()` (`run_sweep.py:136-139`); warm-start `enqueue_trial` only on a
  fresh Stage-A study with `skip_if_exists` (`run_sweep.py:192-196`); top-k extraction for stage
  transition (`top_k_params`, `run_sweep.py:167-170`). RTF is audio-second-weighted
  (`objective.py:99-103`, asserted `test_objective.py:59-67`). `lm_enabled=False`/`return_segments=True`
  hard-guaranteed every trial.
- **Engine is booted once (module-level singleton, `engine.py:17-40`)**, not per trial.
- **Manifest builder logs drops (no silent drops).** `ref_no_wav` counted and `log.info`-ed
  (`build_manifest.py:95-97,151`); asserted in `test_unpaired_ref_is_dropped_and_counted`.

---

## Blockers for Step 6 (must-fix before the real sweep)

1. **Fix the data gap (Finding 1).** Get 20250813 into the manifest, or get an explicit human waiver
   that 0813 is excluded — and if waived, update design §2 and the objective's per-date expectation.
   Current state silently runs a 2-date, 12-row sweep.
2. **Run Step 0 for real (Finding 2).** Execute `smoke_step0.py` on the GPU host; record boot OK,
   one l/r hyp, RTF, and the align verdict. Set `ALIGN_SUPPORTED` from the observed
   `output_changed` result (currently defaults to 0 / align excluded — unverified).
3. **Run one real end-to-end Stage-A smoke (Finding 3).** `--n-trials 1` with the real engine and a
   live `evaluating-cer`, and confirm `cer_micro` ≈ the service `weightedCer` for that run (design
   §6 DoD: in-loop ≈ final cited CER). This is the only thing that proves the HTTP marshalling,
   stem round-trip, and RTF measurement against reality.
4. (Recommended, not strictly blocking) **Resolve the empty-temp fallback no-op (Finding 5)** before
   committing GPU hours, so `fallback_policy` attribution in TPE is not confounded.

---

## Open questions for the human

- **20250813**: is the missing 0813 data a real availability gap, or a `build_manifest` bug
  (REF_ROOT/WAV_ROOT pointing at a tree that lacks 0813)? The disk layout already diverges from the
  plan's "one folder" assumption (wav and ref in separate trees — `config.py:47-49`), so a path
  misconfiguration is plausible.
- **Guardrail thresholds**: `hallu_max`/`repeat_max` default to **0.15** and `cer_tie_margin` to
  **0.002** (`config.py:118-120`). design §6 says these are to be tuned *after* Stage-A. Are the
  0.15 starting points intentional, and should a hallucinating trial be a hard `TrialPruned`
  (current behavior) or a soft CER penalty (design §6 offered both)?
- **N-runs-per-trial CER (Finding 4)**: is per-file scoring (one service run per sample, for pruning
  granularity) acceptable operationally, or should the loop batch the trial's files into a single
  `POST /api/runs`? This changes service load by ~N×.
- **Baseline definition** (impl appendix B): for the Step-6 regression baseline, record `DecodeOptions()`
  defaults, the reference.md iter_013 MVP setting, or both?

---

### 5-line summary

1. The sweep is logically sound: objective math, the evaluating-cer HTTP contract, the conditional
   search space, vendored metrics, and Optuna usage were each verified 1:1 against the real upstream code.
2. `python -m pytest -q` → **36 passed, 4 warnings** (benign Optuna experimental-arg warnings).
3. Blockers are environmental/data, not logic: 20250813 is missing (manifest = 12 rows, 2 dates),
   and no real GPU transcription or live CER call has ever run (all tests mock both).
4. Notable lesser issues: per-file CER = N HTTP runs/trial (major-efficiency), empty-tuple
   `temperature_fallback` makes `fallback_policy` a silent no-op, and one CER-client test passes for
   the wrong reason (positional-arg mismatch in the fake).
5. Proceed to Step 6 only after loading 0813, running Step 0 + a 1-trial real end-to-end smoke, and
   confirming in-loop `cer_micro` matches the service `weightedCer`.
