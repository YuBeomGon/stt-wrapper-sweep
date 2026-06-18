"""Step 4 DoD: sampled invariants over the flat active search space."""

from __future__ import annotations

import optuna
import pytest

from sweep.search_space import _SUPPRESS_TOKENS, _TEMP_FALLBACKS, build_options

optuna.logging.set_verbosity(optuna.logging.WARNING)

STAGES = ["A", "B", "C"]


def _run(stage: str = "C", align_supported: bool = False, n: int = 1000):
    results = []

    def objective(trial):
        opts = build_options(trial, stage, align_supported=align_supported)
        results.append(opts)
        return 0.0

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(objective, n_trials=n)
    return results


@pytest.mark.parametrize("stage", STAGES)
def test_stage_is_label_only_and_invariants_hold(stage):
    for opts in _run(stage, align_supported=(stage == "C"), n=300):
        assert opts.num_hypotheses <= opts.beam_size
        assert opts.num_hypotheses <= int(opts.beam_size * opts.patience)
        assert opts.num_hypotheses >= 1
        assert opts.lm_enabled is False
        assert opts.return_segments is True
        assert opts.return_scores is False
        assert opts.return_nbest is False


def test_backbone_fixed():
    for opts in _run(n=300):
        assert opts.window_seconds == 30.0
        assert opts.min_advance_seconds == 20.0
        assert opts.silence_percentile == 20.0
        assert opts.timestamp_resolution == 0.02
        assert opts.language == "ko"
        assert opts.task == "transcribe"


def test_flat_search_ranges():
    for opts in _run(align_supported=True):
        assert 1 <= opts.beam_size <= 16
        assert 1 <= opts.num_hypotheses <= 16
        assert 0.5 <= opts.patience <= 5.0
        assert 0.0 <= opts.length_penalty <= 3.0
        assert 1.0 <= opts.repetition_penalty <= 3.0
        assert 0 <= opts.no_repeat_ngram_size <= 10
        assert 256 <= opts.max_length <= 512
        assert opts.sampling_topk in (1, 5, 10, 0)
        assert opts.sampling_temperature in (0.0, 0.2, 0.4, 0.8)
        assert isinstance(opts.suppress_blank, bool)
        assert opts.suppress_tokens in _SUPPRESS_TOKENS
        assert 0 <= opts.max_initial_timestamp_index <= 100
        assert -10.0 <= opts.logprob_threshold <= 0.0
        assert 0.3 <= opts.no_speech_threshold <= 0.95
        assert 1.0 <= opts.compression_ratio_threshold <= 10.0
        assert opts.temperature_fallback in _TEMP_FALLBACKS
        assert opts.context_policy in ("off", "confidence_gated")
        assert opts.language_policy in ("fixed", "per_window_confident")
        assert isinstance(opts.suppress_cjk_kana, bool)


def test_conditional_knobs():
    for opts in _run(align_supported=True):
        if opts.sampling_topk == 1:
            assert opts.sampling_temperature == 0.0
        if not opts.temperature_fallback:
            assert opts.fallback_sampling_topk == 0
        else:
            assert 0 <= opts.fallback_sampling_topk <= 50
        if opts.language_policy == "fixed":
            assert opts.language_override_prob == 0.7
        else:
            assert 0.0 <= opts.language_override_prob <= 1.0
        if opts.context_policy == "off":
            assert opts.max_context_tokens == 200
        else:
            assert 0 <= opts.max_context_tokens <= 448


def test_align_excluded_when_unsupported():
    """With align_supported=False, align_tail_trim must always stay off."""
    for opts in _run(align_supported=False):
        assert opts.align_tail_trim is False


def test_align_can_register_when_supported():
    opts_list = _run(align_supported=True)
    assert any(opts.align_tail_trim for opts in opts_list)
    for opts in opts_list:
        if opts.align_tail_trim:
            assert 0.0 <= opts.align_prob_floor <= 1.0
            assert 1 <= opts.align_min_run <= 100
            assert isinstance(opts.align_trigger_low_logprob, bool)
            assert isinstance(opts.align_trigger_degenerate, bool)


def test_invalid_stage_raises():
    study = optuna.create_study()
    with pytest.raises(ValueError):
        study.optimize(lambda t: build_options(t, "Z") and 0.0, n_trials=1)
