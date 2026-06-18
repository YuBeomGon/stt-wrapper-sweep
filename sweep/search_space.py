"""Optuna trial -> ``DecodeOptions`` flat active search space.

This branch keeps the ``main`` idea of exploring the generalized decoder surface,
but the old A/B/C staged taxonomy is retired.  Every trial samples one flat space
over the currently installed ``whisper_lm_fusion.DecodeOptions`` fields that the
engine actually accepts.

Excluded on purpose:
- legacy/fake axes not present in the current engine: selection_policy,
  fallback_policy, token_mbr, dual_band.
- backbone/IO constants: language/task/window/min_advance/silence/timestamp.
- LM fusion and diagnostics outputs: lm_enabled stays false, return_segments true.

Invariants:
- ``num_hypotheses = min(beam_size, nbest_k, floor(beam_size * patience))``.
- conditional knobs are suggested only when their gate is active.
- align knobs are registered only when the backend supports align().
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from whisper_lm_fusion import DecodeOptions


# ``stage`` survives only as a backwards-compatible CLI/study label.
STAGES = ("A", "B", "C")

_TEMP_FALLBACKS: tuple[tuple[float, ...], ...] = (
    (),
    (0.2, 0.4),
    (0.2, 0.4, 0.6),
    (0.0, 0.4, 0.8),
    (0.4, 0.8),
)
_SUPPRESS_TOKENS: tuple[tuple[int, ...], ...] = (
    (-1,),  # model config default symbol set
    (),  # no explicit suppression
)


def _base_options() -> "DecodeOptions":
    from whisper_lm_fusion import DecodeOptions

    return replace(
        DecodeOptions(),
        language="ko",
        task="transcribe",
        window_seconds=30.0,
        min_advance_seconds=20.0,
        silence_percentile=20.0,
        timestamp_resolution=0.02,
        lm_enabled=False,
        return_segments=True,
        return_scores=False,
        return_nbest=False,
    )


def _suggest_flat(trial, align_supported: bool) -> dict[str, Any]:
    params: dict[str, Any] = {}

    # --- CT2 search surface -------------------------------------------------
    beam_size = trial.suggest_int("beam_size", 1, 16)
    nbest_k = trial.suggest_int("nbest_k", 1, 16)
    patience = 1.0
    params["beam_size"] = beam_size
    if beam_size > 1:
        patience = trial.suggest_float("patience", 0.5, 5.0)
        params["patience"] = patience
        params["length_penalty"] = trial.suggest_float("length_penalty", 0.0, 3.0)
    params["num_hypotheses"] = _safe_num_hypotheses(beam_size, nbest_k, patience)

    params["repetition_penalty"] = trial.suggest_float("repetition_penalty", 1.0, 3.0)
    params["no_repeat_ngram_size"] = trial.suggest_int("no_repeat_ngram_size", 0, 10)
    params["max_length"] = trial.suggest_int("max_length", 256, 512)

    sampling_topk = trial.suggest_categorical("sampling_topk", [1, 5, 10, 0])
    params["sampling_topk"] = sampling_topk
    if sampling_topk == 1:
        params["sampling_temperature"] = 0.0
    else:
        params["sampling_temperature"] = trial.suggest_categorical(
            "sampling_temperature", [0.0, 0.2, 0.4, 0.8]
        )

    params["suppress_blank"] = trial.suggest_categorical("suppress_blank", [True, False])
    suppress_idx = trial.suggest_categorical(
        "suppress_tokens_idx", list(range(len(_SUPPRESS_TOKENS)))
    )
    params["suppress_tokens"] = _SUPPRESS_TOKENS[suppress_idx]
    params["max_initial_timestamp_index"] = trial.suggest_int(
        "max_initial_timestamp_index", 0, 100
    )

    # --- acceptance / failure gates ---------------------------------------
    params["logprob_threshold"] = trial.suggest_float("logprob_threshold", -10.0, 0.0)
    params["no_speech_threshold"] = trial.suggest_float("no_speech_threshold", 0.3, 0.95)
    params["compression_ratio_threshold"] = trial.suggest_float(
        "compression_ratio_threshold", 1.0, 10.0
    )

    # --- temperature-fallback climb ---------------------------------------
    temp_idx = trial.suggest_categorical(
        "temperature_fallback_idx", list(range(len(_TEMP_FALLBACKS)))
    )
    ladder = _TEMP_FALLBACKS[temp_idx]
    params["temperature_fallback"] = ladder
    if ladder:
        params["fallback_sampling_topk"] = trial.suggest_int("fallback_sampling_topk", 0, 50)

    # --- language / script / context --------------------------------------
    language_policy = trial.suggest_categorical(
        "language_policy", ["fixed", "per_window_confident"]
    )
    params["language_policy"] = language_policy
    if language_policy != "fixed":
        params["language_override_prob"] = trial.suggest_float(
            "language_override_prob", 0.0, 1.0
        )

    params["suppress_cjk_kana"] = trial.suggest_categorical(
        "suppress_cjk_kana", [True, False]
    )

    context_policy = trial.suggest_categorical(
        "context_policy", ["off", "confidence_gated"]
    )
    params["context_policy"] = context_policy
    if context_policy != "off":
        params["max_context_tokens"] = trial.suggest_int("max_context_tokens", 0, 448)

    # --- align tail trim ----------------------------------------------------
    if align_supported and trial.suggest_categorical("align_tail_trim", [False, True]):
        params["align_tail_trim"] = True
        params["align_prob_floor"] = trial.suggest_float("align_prob_floor", 0.0, 1.0)
        params["align_min_run"] = trial.suggest_int("align_min_run", 1, 100)
        params["align_trigger_low_logprob"] = trial.suggest_categorical(
            "align_trigger_low_logprob", [True, False]
        )
        params["align_trigger_degenerate"] = trial.suggest_categorical(
            "align_trigger_degenerate", [True, False]
        )
    else:
        params["align_tail_trim"] = False

    return params


def build_options(
    trial,
    stage: str,
    base: "DecodeOptions | None" = None,
    align_supported: bool = False,
) -> "DecodeOptions":
    """Sample the flat active space and compose onto a fixed base.

    ``stage`` is accepted for backwards-compatible CLI/study naming only.
    """
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")

    base = base or _base_options()
    params = _suggest_flat(trial, align_supported)

    # hard guarantees
    params["lm_enabled"] = False
    params["return_segments"] = True
    params["return_scores"] = False
    params["return_nbest"] = False
    params["num_hypotheses"] = _safe_num_hypotheses(
        int(params["beam_size"]),
        int(params["num_hypotheses"]),
        float(params.get("patience", 1.0)),
    )

    return replace(base, **params)


def _safe_num_hypotheses(beam_size: int, nbest_k: int, patience: float) -> int:
    """Return an engine-valid number of hypotheses."""
    max_by_patience = max(1, math.floor(float(beam_size) * float(patience)))
    return max(1, min(int(beam_size), int(nbest_k), max_by_patience))
