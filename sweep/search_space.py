"""Optuna trial -> ``DecodeOptions`` for the **best-phase3-013 engine**.

This is a single, flat search space (no A/B/C stages).  The engine rewrite
(``whisper_lm_fusion`` branch ``rewrite/best-phase3-013``) baked the verified best
decoder in and removed the unverified self-evolve generalizations, so the old
group taxonomy no longer maps to anything.  What remains sweepable is the CT2
``Whisper.generate`` shaping surface plus the few real policy toggles the best
decoder exposes.

Swept knobs (one shot per trial):
- search       : beam_size, num_hypotheses(=min(beam,nbest_k)), patience(beam>1),
                 length_penalty
- repetition   : repetition_penalty, no_repeat_ngram_size  (dominant in screening)
- gates        : logprob_threshold, compression_ratio_threshold
- context      : context_policy(off|confidence_gated) + max_context_tokens(gated)
- fallback     : temperature_fallback ladder (incl. ()=off) + fallback_sampling_topk
- language     : language_policy(fixed|per_window_confident) + language_override_prob
- script mask  : suppress_cjk_kana
- align        : align_tail_trim (+ floor/min_run) — only if backend supports align

Frozen at the best decoder's defaults (NOT swept — see ``_base_options``):
backbone (window/seek), no_speech_threshold, first-pass sampling
(topk/topp/temperature = greedy), max_length, suppress_blank, suppress_tokens,
max_initial_timestamp_index, align triggers, lm off, segments on.

Invariants:
- ``num_hypotheses = min(beam_size, nbest_k)`` (cannot exceed beam).
- conditional params (patience, max_context_tokens, fallback_sampling_topk,
  language_override_prob, align_*) are only suggested when their gate is active;
  otherwise the base default carries through.
- ``lm_enabled=False`` and ``return_segments=True`` always.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from whisper_lm_fusion import DecodeOptions


# temperature-fallback ladders, indexed (Optuna can't suggest tuples directly).
# Index 0 = () = fallback OFF (the engine reads an empty tuple as "no climb"); the
# rest are active climbs decoded at beam_size=1 with sampling.  Expressing "off"
# as the empty ladder matches the new engine: there is no separate fallback enum.
_TEMP_FALLBACKS: tuple[tuple[float, ...], ...] = (
    (),
    (0.2, 0.4),
    (0.2, 0.4, 0.6),
    (0.4, 0.8),
)


# Exact verified best decoder point, in Optuna *suggest-name* space (matches the
# keys _suggest() registers).  Enqueued as trial 0 (warm-start anchor) so the run
# first reproduces the known best CER — a harness check and a search seed.
# NOTE: requires ALIGN_SUPPORTED=1 at runtime, else the align_* keys are never
# suggested (align dimension off) and Optuna ignores them.  cjk=False gives
# best-decoder parity; the deploy default is suppress_cjk_kana=True.
BEST_ANCHOR: dict[str, Any] = {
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
    "temperature_fallback_idx": 2,  # _TEMP_FALLBACKS[2] == (0.2, 0.4, 0.6)
    "fallback_sampling_topk": 0,
    "language_policy": "per_window_confident",
    "language_override_prob": 0.7,
    "suppress_cjk_kana": False,
    "align_tail_trim": True,
    "align_prob_floor": 0.3,
    "align_min_run": 8,
}

# The ONLY keys an LLM-driven loop may set — exactly the sweepable search surface
# (== BEST_ANCHOR's suggest-name keys).  Anything outside this set is rejected, so
# the frozen base (backbone, first-pass sampling, no_speech, lm/segments, …) can
# NEVER be touched by the optimizer.  This is the structural "search params only"
# guarantee.
ALLOWED_SEARCH_KEYS: frozenset[str] = frozenset(BEST_ANCHOR.keys())

# Shared Optuna + LLM bounds.  Bayesian and LLM sweeps intentionally use the same
# key set and numeric/enum domain so their results are directly comparable.
#
# Int knobs that drive GPU time / VRAM get an OPERATIONAL ceiling, not the model's
# theoretical max: a long eval-of-record must not blow up (or OOM) from a single
# absurd value.  ``beam_size`` is the dominant cost driver, so it is capped well above
# the old discrete candidates (1/5/10) but far below a runaway 64-wide beam.
_INT_BOUNDS: dict[str, tuple[int, int]] = {
    "beam_size": (1, 16),
    "nbest_k": (1, 16),
    "no_repeat_ngram_size": (0, 10),
    "max_context_tokens": (0, 448),
    "temperature_fallback_idx": (0, len(_TEMP_FALLBACKS) - 1),
    "fallback_sampling_topk": (0, 50),
    "align_min_run": (1, 100),
}
_FLOAT_BOUNDS: dict[str, tuple[float, float]] = {
    "patience": (0.5, 5.0),
    "length_penalty": (0.0, 3.0),
    "repetition_penalty": (1.0, 3.0),
    "logprob_threshold": (-10.0, 0.0),
    "compression_ratio_threshold": (1.0, 10.0),
    "language_override_prob": (0.0, 1.0),
    "align_prob_floor": (0.0, 1.0),
}
_ENUM_CHOICES: dict[str, frozenset[str]] = {
    "context_policy": frozenset({"off", "confidence_gated"}),
    "language_policy": frozenset({"fixed", "per_window_confident"}),
}
_BOOL_KEYS: frozenset[str] = frozenset({"suppress_cjk_kana", "align_tail_trim"})


def _base_options() -> "DecodeOptions":
    from whisper_lm_fusion import DecodeOptions

    # Start from the engine's own defaults (= verified best decoder) and pin only
    # what must never be swept.  Everything the sweep does not touch therefore
    # reproduces the best decoder exactly.
    return replace(
        DecodeOptions(),
        language="ko",
        task="transcribe",
        # backbone (design.md §5.0)
        window_seconds=30.0,
        min_advance_seconds=20.0,
        silence_percentile=20.0,
        timestamp_resolution=0.02,
        # no_speech_threshold frozen: turbo's no-speech head is unreliable (Stage A
        # fANOVA ~0.001) AND it now feeds is_confident(); keep high so the gate is
        # effectively off (rarely skips real speech / suppresses fallback).
        no_speech_threshold=0.9,
        # first-pass decoding stays greedy beam search (best decoder); sampling is
        # only used inside the temperature-fallback climb, which the engine forces.
        sampling_topk=1,
        sampling_temperature=0.0,
        lm_enabled=False,
        return_segments=True,
    )


def _suggest(trial, align_supported: bool) -> dict[str, Any]:
    params: dict[str, Any] = {}

    # --- search -----------------------------------------------------------
    beam_size = trial.suggest_int("beam_size", *_INT_BOUNDS["beam_size"])
    nbest_k = trial.suggest_int("nbest_k", *_INT_BOUNDS["nbest_k"])
    params["beam_size"] = beam_size
    patience = 1.0
    if beam_size > 1:
        patience = trial.suggest_float("patience", *_FLOAT_BOUNDS["patience"])
        params["patience"] = patience
        # length_penalty only acts on beam search; a no-op at beam=1, so gate it
        # under beam>1 to keep TPE's attribution clean (review point 5).
        params["length_penalty"] = trial.suggest_float(
            "length_penalty", *_FLOAT_BOUNDS["length_penalty"]
        )
    params["num_hypotheses"] = _safe_num_hypotheses(beam_size, nbest_k, patience)

    # --- repetition (dominant levers in screening) ------------------------
    params["repetition_penalty"] = trial.suggest_float(
        "repetition_penalty", *_FLOAT_BOUNDS["repetition_penalty"]
    )
    params["no_repeat_ngram_size"] = trial.suggest_int(
        "no_repeat_ngram_size", *_INT_BOUNDS["no_repeat_ngram_size"]
    )

    # --- acceptance / failure gates ---------------------------------------
    params["logprob_threshold"] = trial.suggest_float(
        "logprob_threshold", *_FLOAT_BOUNDS["logprob_threshold"]
    )
    params["compression_ratio_threshold"] = trial.suggest_float(
        "compression_ratio_threshold", *_FLOAT_BOUNDS["compression_ratio_threshold"]
    )

    # --- confidence-gated context carry -----------------------------------
    context_policy = trial.suggest_categorical(
        "context_policy", sorted(_ENUM_CHOICES["context_policy"])
    )
    params["context_policy"] = context_policy
    if context_policy != "off":
        params["max_context_tokens"] = trial.suggest_int(
            "max_context_tokens", *_INT_BOUNDS["max_context_tokens"]
        )

    # --- temperature fallback ladder (idx 0 == off) -----------------------
    temp_idx = trial.suggest_int(
        "temperature_fallback_idx", *_INT_BOUNDS["temperature_fallback_idx"]
    )
    temp_ladder = _TEMP_FALLBACKS[temp_idx]
    params["temperature_fallback"] = temp_ladder
    if temp_ladder:  # active climb -> expose its sampling width (0 = full dist.)
        params["fallback_sampling_topk"] = trial.suggest_int(
            "fallback_sampling_topk", *_INT_BOUNDS["fallback_sampling_topk"]
        )

    # --- per-window language branch ---------------------------------------
    language_policy = trial.suggest_categorical(
        "language_policy", sorted(_ENUM_CHOICES["language_policy"])
    )
    params["language_policy"] = language_policy
    if language_policy != "fixed":
        params["language_override_prob"] = trial.suggest_float(
            "language_override_prob", *_FLOAT_BOUNDS["language_override_prob"]
        )

    # --- script mask ------------------------------------------------------
    params["suppress_cjk_kana"] = trial.suggest_categorical(
        "suppress_cjk_kana", [True, False]
    )

    # --- align()-posterior tail trim (only if backend supports align) -----
    if align_supported and trial.suggest_categorical("align_tail_trim", [False, True]):
        params["align_tail_trim"] = True
        params["align_prob_floor"] = trial.suggest_float(
            "align_prob_floor", *_FLOAT_BOUNDS["align_prob_floor"]
        )
        params["align_min_run"] = trial.suggest_int(
            "align_min_run", *_INT_BOUNDS["align_min_run"]
        )
    else:
        params["align_tail_trim"] = False

    return params


def build_options(
    trial,
    base: "DecodeOptions | None" = None,
    *,
    align_supported: bool = False,
) -> "DecodeOptions":
    """Sample the full flat space once and compose onto a fixed base."""
    base = base or _base_options()
    params = _suggest(trial, align_supported)

    # hard guarantees (never sweepable)
    params["lm_enabled"] = False
    params["return_segments"] = True

    # final clamp safety: CT2 also requires num_hypotheses <= beam_size * patience.
    params["num_hypotheses"] = _safe_num_hypotheses(
        int(params["beam_size"]),
        int(params["num_hypotheses"]),
        float(params.get("patience", 1.0)),
    )

    return replace(base, **params)


# ---------------------------------------------------------------------------
# LLM-driven path: build DecodeOptions from an explicit params dict (no Optuna).
# ---------------------------------------------------------------------------

def _validate_search_params(params: dict[str, Any]) -> None:
    """Type/range/enum validation for an LLM-supplied params dict (reject, don't clamp)."""
    errs: list[str] = []
    for k, v in params.items():
        if k in _BOOL_KEYS:
            if not isinstance(v, bool):
                errs.append(f"{k} must be a bool, got {v!r}")
        elif k in _ENUM_CHOICES:
            if v not in _ENUM_CHOICES[k]:
                errs.append(f"{k} must be one of {sorted(_ENUM_CHOICES[k])}, got {v!r}")
        elif k in _INT_BOUNDS:
            lo, hi = _INT_BOUNDS[k]
            if isinstance(v, bool) or not isinstance(v, int):
                errs.append(f"{k} must be an int, got {v!r}")
            elif not lo <= v <= hi:
                errs.append(f"{k} out of range [{lo}, {hi}]: {v}")
        elif k in _FLOAT_BOUNDS:
            lo, hi = _FLOAT_BOUNDS[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                errs.append(f"{k} must be a number, got {v!r}")
            elif not lo <= v <= hi:
                errs.append(f"{k} out of range [{lo}, {hi}]: {v}")
    if errs:
        raise ValueError("invalid search params: " + "; ".join(errs))


def build_options_from_params(
    params: dict[str, Any],
    base: "DecodeOptions | None" = None,
    *,
    align_supported: bool = False,
) -> "DecodeOptions":
    """Compose DecodeOptions from an explicit suggest-name params dict.

    Mirrors ``_suggest``'s derivations/gating but reads values from ``params``
    instead of an Optuna trial.  Used by the LLM-in-the-loop driver.

    - Rejects any key not in :data:`ALLOWED_SEARCH_KEYS` (frozen base is off-limits).
    - Applies the same invariants: ``num_hypotheses`` is clamped to both
      ``beam_size`` and CT2's ``beam_size * patience`` limit,
      ``temperature_fallback = _TEMP_FALLBACKS[idx]``, conditional knobs only when
      their gate is active, ``lm_enabled=False`` / ``return_segments=True`` always.
    - Continuous knobs accept any in-range float (not just the categorical choices);
      out-of-range / wrong-type values raise ``ValueError`` early.
    """
    bad = set(params) - ALLOWED_SEARCH_KEYS
    if bad:
        raise ValueError(
            f"non-search keys not allowed (frozen base is off-limits): {sorted(bad)}; "
            f"allowed = {sorted(ALLOWED_SEARCH_KEYS)}"
        )
    _validate_search_params(params)

    base = base or _base_options()
    p = {**BEST_ANCHOR, **params}  # fill any unspecified knob from the anchor

    beam = int(p["beam_size"])
    if beam < 1:
        raise ValueError(f"beam_size must be >= 1, got {beam}")
    nbest = int(p["nbest_k"])
    if nbest < 1:
        raise ValueError(f"nbest_k must be >= 1, got {nbest}")

    patience = float(p["patience"]) if beam > 1 else 1.0
    fields: dict[str, Any] = {
        "beam_size": beam,
        "num_hypotheses": _safe_num_hypotheses(beam, nbest, patience),
        "repetition_penalty": float(p["repetition_penalty"]),
        "no_repeat_ngram_size": int(p["no_repeat_ngram_size"]),
        "logprob_threshold": float(p["logprob_threshold"]),
        "compression_ratio_threshold": float(p["compression_ratio_threshold"]),
        "context_policy": str(p["context_policy"]),
        "language_policy": str(p["language_policy"]),
        "suppress_cjk_kana": bool(p["suppress_cjk_kana"]),
        # hard guarantees (never sweepable)
        "lm_enabled": False,
        "return_segments": True,
    }

    # length_penalty / patience only act on beam search (no-op at beam=1)
    if beam > 1:
        fields["patience"] = patience
        fields["length_penalty"] = float(p["length_penalty"])

    # context carry token budget only when gated on
    if fields["context_policy"] != "off":
        fields["max_context_tokens"] = int(p["max_context_tokens"])

    # temperature-fallback ladder by index (0 == off); sampling width only if active
    idx = int(p["temperature_fallback_idx"])
    if not 0 <= idx < len(_TEMP_FALLBACKS):
        raise ValueError(
            f"temperature_fallback_idx out of range 0..{len(_TEMP_FALLBACKS) - 1}: {idx}"
        )
    ladder = _TEMP_FALLBACKS[idx]
    fields["temperature_fallback"] = ladder
    if ladder:
        fields["fallback_sampling_topk"] = int(p["fallback_sampling_topk"])

    # per-window language override probability only when that policy is active
    if fields["language_policy"] != "fixed":
        prob = float(p["language_override_prob"])
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f"language_override_prob must be in [0,1], got {prob}")
        fields["language_override_prob"] = prob

    # align tail-trim only when the backend supports align()
    if align_supported and bool(p["align_tail_trim"]):
        floor = float(p["align_prob_floor"])
        if not 0.0 <= floor <= 1.0:
            raise ValueError(f"align_prob_floor must be in [0,1], got {floor}")
        fields["align_tail_trim"] = True
        fields["align_prob_floor"] = floor
        fields["align_min_run"] = int(p["align_min_run"])
    else:
        fields["align_tail_trim"] = False

    return replace(base, **fields)


def _safe_num_hypotheses(beam_size: int, nbest_k: int, patience: float) -> int:
    """Return an engine-valid num_hypotheses.

    CT2 rejects ``num_hypotheses > beam_size * patience``.  The search surface keeps
    ``nbest_k`` as the user's/searcher's intent, while the executable option is
    safely clamped to the backend limit.
    """
    max_by_patience = max(1, math.floor(float(beam_size) * float(patience)))
    return max(1, min(int(beam_size), int(nbest_k), max_by_patience))
