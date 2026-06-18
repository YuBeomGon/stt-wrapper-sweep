"""Invariants over the flat best-phase3-013 search space (1000-sample sweep)."""

from __future__ import annotations

import dataclasses

import optuna

from sweep.search_space import _TEMP_FALLBACKS, build_options

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _run(align_supported: bool = False, n: int = 1000):
    results = []

    def objective(trial):
        results.append(build_options(trial, align_supported=align_supported))
        return 0.0

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(objective, n_trials=n)
    return results


def test_options_only_use_real_decodeoptions_fields():
    """build_options must never set a knob the new DecodeOptions dropped."""
    from whisper_lm_fusion import DecodeOptions

    valid = {f.name for f in dataclasses.fields(DecodeOptions)}
    # the suggest keys we map onto DecodeOptions
    for opts in _run(align_supported=True, n=50):
        assert set(dataclasses.asdict(opts)) <= valid


def test_num_hypotheses_never_exceeds_beam():
    for opts in _run(align_supported=True):
        assert 1 <= opts.num_hypotheses <= opts.beam_size


def test_num_hypotheses_never_exceeds_beam_times_patience():
    for opts in _run(align_supported=True):
        patience = getattr(opts, "patience", 1.0)
        assert opts.num_hypotheses <= opts.beam_size * patience


def test_fusion_off_and_segments_on():
    for opts in _run(n=200):
        assert opts.lm_enabled is False
        assert opts.return_segments is True


def test_backbone_and_frozen_knobs():
    for opts in _run(n=200):
        assert opts.window_seconds == 30.0
        assert opts.min_advance_seconds == 20.0
        assert opts.silence_percentile == 20.0
        assert opts.language == "ko"
        assert opts.task == "transcribe"
        # frozen: first-pass greedy + unreliable no-speech head
        assert opts.no_speech_threshold == 0.9
        assert opts.sampling_topk == 1
        assert opts.sampling_temperature == 0.0


def test_swept_ranges():
    for opts in _run():
        assert 1 <= opts.beam_size <= 16
        assert -10.0 <= opts.logprob_threshold <= 0.0
        assert 1.0 <= opts.compression_ratio_threshold <= 10.0
        assert 0.0 <= opts.length_penalty <= 3.0
        assert 1.0 <= opts.repetition_penalty <= 3.0
        assert 0 <= opts.no_repeat_ngram_size <= 10
        assert opts.context_policy in ("off", "confidence_gated")
        assert opts.language_policy in ("fixed", "per_window_confident")


def test_context_tokens_only_when_gated():
    # max_context_tokens is only sampled when context carry is on; otherwise the
    # base default is irrelevant to the decode path (context_policy == "off").
    seen_gated = False
    for opts in _run():
        if opts.context_policy == "confidence_gated":
            seen_gated = True
            assert 0 <= opts.max_context_tokens <= 448
    assert seen_gated, "confidence_gated never sampled in 1000 trials"


def test_fallback_ladder_and_off_case():
    seen_off = seen_on = False
    for opts in _run():
        assert opts.temperature_fallback in _TEMP_FALLBACKS
        if opts.temperature_fallback == ():
            seen_off = True
        else:
            seen_on = True
            assert 0 <= opts.fallback_sampling_topk <= 50
    assert seen_off and seen_on, "both fallback off and active ladders must be reachable"


def test_language_override_prob_when_per_window():
    seen = False
    for opts in _run():
        if opts.language_policy == "per_window_confident":
            seen = True
            assert 0.0 <= opts.language_override_prob <= 1.0
    assert seen, "per_window_confident never sampled in 1000 trials"


def test_repetition_off_cases_reachable():
    opts_list = _run()
    assert 0 in {o.no_repeat_ngram_size for o in opts_list}


def test_align_excluded_when_unsupported():
    for opts in _run(align_supported=False):
        assert opts.align_tail_trim is False


def test_align_can_register_when_supported():
    seen_on = any(opts.align_tail_trim for opts in _run(align_supported=True))
    assert seen_on, "align_tail_trim never turned on though supported"


def test_from_params_rejects_frozen_keys():
    import pytest

    from sweep.search_space import BEST_ANCHOR, build_options_from_params

    with pytest.raises(ValueError):
        build_options_from_params(
            {**BEST_ANCHOR, "no_speech_threshold": 0.5}, align_supported=True
        )


def test_from_params_rejects_out_of_range_and_bad_types():
    import pytest

    from sweep.search_space import BEST_ANCHOR, build_options_from_params

    for bad in (
        {"logprob_threshold": 99},        # out of range
        {"context_policy": "always"},     # dropped enum value
        {"suppress_cjk_kana": "false"},   # str, not bool (bool('false') is True!)
        {"patience": 999},                # out of range
        {"repetition_penalty": -5},       # out of range
        {"beam_size": 0},                 # < 1
        {"beam_size": 64},                # > operational ceiling (time/OOM runaway)
        {"nbest_k": 64},                  # > operational ceiling
        {"fallback_sampling_topk": 100},  # > operational ceiling
    ):
        with pytest.raises(ValueError):
            build_options_from_params({**BEST_ANCHOR, **bad}, align_supported=True)


def test_from_params_accepts_free_floats_and_gates():
    from sweep.search_space import BEST_ANCHOR, build_options_from_params

    o = build_options_from_params(
        {**BEST_ANCHOR, "patience": 1.37, "logprob_threshold": -0.93},
        align_supported=True,
    )
    assert o.patience == 1.37 and o.logprob_threshold == -0.93
    assert o.lm_enabled is False and o.return_segments is True
    # beam=1 must drop length_penalty/patience gating without error
    o1 = build_options_from_params(
        {**BEST_ANCHOR, "beam_size": 1}, align_supported=True
    )
    assert o1.beam_size == 1 and o1.num_hypotheses == 1
    # exploration headroom past the discrete candidates (1/5/10) up to the ceiling
    o16 = build_options_from_params(
        {**BEST_ANCHOR, "beam_size": 16, "nbest_k": 12}, align_supported=True
    )
    assert o16.beam_size == 16 and o16.num_hypotheses == 12
    # CT2 rejects num_hypotheses > beam_size * patience; explicit LLM params use
    # the same executable clamp as Bayesian suggestions.
    low_patience = build_options_from_params(
        {**BEST_ANCHOR, "beam_size": 10, "nbest_k": 15, "patience": 0.89},
        align_supported=True,
    )
    assert low_patience.num_hypotheses <= low_patience.beam_size * low_patience.patience
    assert low_patience.num_hypotheses == 8
