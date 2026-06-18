"""Trial evaluation: hyps -> char-weighted MICRO CER (+ per-date) + aux -> TrialResult.

design.md §6:
- objective = char-weighted MICRO CER = Σ(cer_i · ref_len_i) / Σ ref_len_i, over all
  3 dates' files.  Per-date CER uses the same formula on each date's subset.
- NEVER the service's simple ``cer_mean`` (that is an unweighted mean).
- hallucination / repeated-text are REFERENCE signals only: computed and logged
  (and used for post-hoc tie-break), but they NEVER prune a trial.  In this domain
  (long agent-side call transcripts) repeated-text rate is a near-constant property
  of the data (~0.68 regardless of decode params), so using it as a hard gate would
  veto every trial.  ``flag_note`` records when a reference threshold was exceeded,
  for analysis — it is advisory, not enforced.
- RTF is aggregated (audio-second-weighted) for tie-break/Pareto, not in objective.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from sweep.cer_client import SampleCer
from sweep.config import Config, load_config
from sweep.metrics import (
    hallucination_phrase_hit_rate,
    length_ratio_stats,
    no_speech_hallucination_rate,
    repeated_text_rate,
)
from sweep.transcribe import ChannelHyp

log = logging.getLogger("sweep.objective")


@dataclass
class TrialResult:
    cer_micro: float
    cer_by_date: dict[str, float]  # {"20250704": .., "20250715": .., "20250813": ..}
    hallu_rate: float
    repeat_rate: float
    no_speech_hallu_rate: float
    length_mean_ratio: float
    rtf_mean: float
    n_samples: int
    # advisory only: set when a reference signal (hallu/repeat) exceeded its
    # threshold.  Logged for tie-break/analysis — NEVER prunes the trial.
    flag_note: str | None = None

    def as_user_attrs(self) -> dict[str, object]:
        """Flat dict for ``trial.set_user_attr`` logging (design.md §8)."""
        attrs: dict[str, object] = {
            "cer_micro": self.cer_micro,
            "hallu_rate": self.hallu_rate,
            "repeat_rate": self.repeat_rate,
            "no_speech_hallu_rate": self.no_speech_hallu_rate,
            "length_mean_ratio": self.length_mean_ratio,
            "rtf_mean": self.rtf_mean,
            "n_samples": self.n_samples,
            "guardrail_flag": self.flag_note or "",
        }
        for date, cer in self.cer_by_date.items():
            attrs[f"cer_{date}"] = cer
        return attrs


def micro_cer(samples: list[SampleCer]) -> float:
    """Σ(cer·ref_len) / Σ ref_len.  Samples with ref_len==0 are excluded."""
    num = 0.0
    den = 0
    for s in samples:
        if s.ref_len_chars <= 0:
            continue
        num += s.cer * s.ref_len_chars
        den += s.ref_len_chars
    return num / den if den else 0.0


def _by_date(samples: list[SampleCer]) -> dict[str, float]:
    buckets: dict[str, list[SampleCer]] = {}
    for s in samples:
        buckets.setdefault(s.date, []).append(s)
    return {date: micro_cer(items) for date, items in sorted(buckets.items())}


def aggregate(
    samples: list[SampleCer],
    hyps: list[ChannelHyp],
    cfg: Config | None = None,
    *,
    refs_by_id: dict[str, str] | None = None,
) -> TrialResult:
    """Aggregate per-sample CER + hyp signals into a :class:`TrialResult`.

    ``samples`` must be aligned to the CER service output; ``hyps`` provides the
    decoded text / RTF for aux metrics.  ``refs_by_id`` (sample_id -> ref text) lets
    length / no-speech metrics compare against refs; optional.
    """
    cfg = cfg or load_config()

    usable = [s for s in samples if s.ref_len_chars > 0]
    cer = micro_cer(usable)
    cer_by_date = _by_date(usable)

    hyp_texts = [h.text for h in hyps]
    # audio-second-weighted RTF (long files dominate wall-clock, as in real runs)
    total_audio = sum(h.audio_sec for h in hyps)
    if total_audio > 0:
        rtf_mean = sum(h.rtf * h.audio_sec for h in hyps) / total_audio
    else:
        rtf_mean = sum(h.rtf for h in hyps) / len(hyps) if hyps else 0.0

    hallu = hallucination_phrase_hit_rate(hyp_texts, list(cfg.hallu_phrases))
    repeat = repeated_text_rate(hyp_texts)

    refs_by_id = refs_by_id or {}
    if refs_by_id:
        ordered_refs = [refs_by_id.get(_sample_id(h), "") for h in hyps]
        no_speech = no_speech_hallucination_rate(ordered_refs, hyp_texts)
        length = length_ratio_stats(ordered_refs, hyp_texts)["mean_ratio"]
    else:
        no_speech = 0.0
        length = 0.0

    # advisory reference flag (NOT a prune trigger — see module docstring)
    flag_note: str | None = None
    if hallu > cfg.hallu_max:
        flag_note = f"hallu_rate {hallu:.3f} > {cfg.hallu_max}"
    elif repeat > cfg.repeat_max:
        flag_note = f"repeat_rate {repeat:.3f} > {cfg.repeat_max}"

    return TrialResult(
        cer_micro=cer,
        cer_by_date=cer_by_date,
        hallu_rate=hallu,
        repeat_rate=repeat,
        no_speech_hallu_rate=no_speech,
        length_mean_ratio=length,
        rtf_mean=rtf_mean,
        n_samples=len(usable),
        flag_note=flag_note,
    )


def _sample_id(hyp: ChannelHyp) -> str:
    return f"{hyp.date}__{hyp.stem}__{hyp.channel}"
