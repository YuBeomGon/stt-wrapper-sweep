"""CER scoring for the sweep — in-process, no external service.

The evaluating-cer **HTTP API is not used** (the service is not deployed).
Backends, selected by ``CER_BACKEND`` (config):

- ``"judge"`` (default) — replicates the evolve harness judge metric
  (``/home/jake/MyProject/side/evolve/aig`` ``judge/normalize.py`` + ``judge/metrics.py``,
  ``STT-PIPELINE-SPEC.md §5.1/§5.2``).  This is the **eval-of-record** that produced
  the ph013 numbers: NFC → drop ``[INAUDIBLE]`` → strip punctuation → lowercase →
  **strip ALL whitespace** (incl. U+3000); CER = edit-distance / ref_chars on that
  text.  Korean spacing errors do NOT count (whitespace removed), so this reads
  lower than ``jiwer``.
- ``"jiwer"`` — legacy char-level ``jiwer.cer`` on lightly-normalized text
  (digit-comma drop + ws-collapse + strip).  Internal spaces are KEPT and count as
  characters, inflating CER vs the judge metric.  Kept for reference only.
- ``"evaluator_lib"`` — call the canonical ``evaluating-cer`` evaluator **as a
  library** (``packages.evaluator``) for domain-normalized CER. Not wired yet.

All backends return per-sample ``cer`` + ``ref_len_chars`` so objective.py can
compute the char-weighted MICRO CER (overall + per-date) — which equals the judge
``corpus_cer`` (Σ edits / Σ ref_chars).  ``sample_id`` encodes
``date__stem__channel``; the date is recovered from it.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import Sequence

from sweep.config import Config, load_config

log = logging.getLogger("sweep.cer_client")

# Legacy normalization — REPLICATES ct2-lm-fusion-runner's text.normalize_text:
# drop digit-grouping commas, collapse whitespace to a single space, strip ends.
# Internal single spaces are KEPT, so they count as characters in jiwer.cer.
_NUM_COMMA = re.compile(r"(?<=\d),(?=\d)")
_WS = re.compile(r"\s+")


def _normalize(text: str) -> str:
    text = _NUM_COMMA.sub("", str(text))
    text = _WS.sub(" ", text)
    return text.strip()


# --- judge normalization (eval-of-record) --------------------------------------
# Verbatim port of evolve/aig judge/normalize.py (STT-PIPELINE-SPEC.md §5.1) so the
# sweep optimizes the SAME metric that produced the ph013 reference numbers.
#   1. Unicode NFC
#   2. remove [INAUDIBLE] token (case-insensitive)
#   3. strip punctuation set (ASCII + common CJK)
#   4. lowercase Latin letters
#   5. keep digits as-is
#   6. strip ALL whitespace (including U+3000)
_INAUDIBLE_RE = re.compile(r"\[INAUDIBLE\]", re.IGNORECASE)
_PUNCT_CHARS = (
    r"""."""
    r""","""
    r"""?!…"""
    r"""「」『』()"'`~@#$%^&*_+=\-:;/\\<>|"""
    r"""·、。"""
    r"""“”‘’"""
    r"""《》〈〉【】〔〕"""
)
_PUNCT_RE = re.compile("[" + re.escape(_PUNCT_CHARS) + "]")
_WHITESPACE_RE = re.compile(r"[\s　]+", re.UNICODE)


def _normalize_judge(text: str) -> str:
    if text is None:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    s = _INAUDIBLE_RE.sub("", s)
    s = _PUNCT_RE.sub("", s)
    s = s.lower()
    s = _WHITESPACE_RE.sub("", s)
    return s


@dataclass
class SampleCer:
    sample_id: str
    date: str
    cer: float
    ref_len_chars: int


def _date_of(sample_id: str) -> str:
    # sample_id encodes "date__stem__channel"
    return sample_id.split("__", 1)[0]


def score(
    pairs: Sequence[tuple[str, str, str]],
    cfg: Config | None = None,
) -> list[SampleCer]:
    """Score ``(ref_text, hyp_text, sample_id)`` triples in-process.

    Backend chosen by ``cfg.cer_backend`` (``CER_BACKEND`` env).
    """
    cfg = cfg or load_config()
    pairs = list(pairs)
    if not pairs:
        return []

    backend = (cfg.cer_backend or "judge").lower()
    if backend == "judge":
        return _score_judge(pairs)
    if backend == "jiwer":
        return _score_jiwer(pairs)
    if backend == "evaluator_lib":
        return _score_evaluator_lib(pairs, cfg)
    raise ValueError(
        f"unknown CER_BACKEND={cfg.cer_backend!r} (use 'judge', 'jiwer' or 'evaluator_lib')"
    )


def _score_judge(pairs: Sequence[tuple[str, str, str]]) -> list[SampleCer]:
    """Eval-of-record: judge §5.1 normalization + char edit-distance / ref_chars.

    Micro-aggregating these (Σ edits / Σ ref_chars) reproduces judge ``corpus_cer``.
    """
    from rapidfuzz.distance import Levenshtein

    out: list[SampleCer] = []
    for ref_text, hyp_text, sample_id in pairs:
        ref_norm = _normalize_judge(ref_text)
        hyp_norm = _normalize_judge(hyp_text)
        ref_chars = len(ref_norm)
        if ref_chars == 0:
            cer = 0.0
        else:
            cer = Levenshtein.distance(ref_norm, hyp_norm) / ref_chars
        out.append(
            SampleCer(
                sample_id=sample_id,
                date=_date_of(sample_id),
                cer=cer,
                ref_len_chars=ref_chars,
            )
        )
    return out


def _score_jiwer(pairs: Sequence[tuple[str, str, str]]) -> list[SampleCer]:
    import jiwer

    out: list[SampleCer] = []
    for ref_text, hyp_text, sample_id in pairs:
        # cer and ref_len_chars on the SAME normalized text (internal spaces kept),
        # matching ct2-lm-fusion-runner so micro CER = Σ edits / Σ ref_chars exactly.
        ref_norm = _normalize(ref_text)
        hyp_norm = _normalize(hyp_text)
        ref_chars = len(ref_norm)
        try:
            cer = float(jiwer.cer(ref_norm, hyp_norm)) if ref_norm else 0.0
        except Exception:  # noqa: BLE001
            cer = 1.0
        out.append(
            SampleCer(
                sample_id=sample_id,
                date=_date_of(sample_id),
                cer=cer,
                ref_len_chars=ref_chars,
            )
        )
    return out


def _score_evaluator_lib(pairs: Sequence[tuple[str, str, str]], cfg: Config) -> list[SampleCer]:
    """Domain-normalized CER via the evaluating-cer evaluator core, in-process.

    Planned: import ``packages.evaluator`` from the local ``../evaluating-cer``
    checkout and call ``evaluate_manifest`` to get per-sample ``cer`` +
    ``ref_len_chars`` with the canonical normalization profile. Not the HTTP API.
    """
    raise NotImplementedError(
        "CER_BACKEND=evaluator_lib not wired yet — install ../evaluating-cer and "
        "call packages.evaluator in-process. Use CER_BACKEND=judge for now."
    )
