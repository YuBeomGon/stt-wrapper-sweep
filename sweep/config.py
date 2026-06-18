"""Env-driven config SSOT for the sweep.

No endpoint URLs or model paths are hardcoded in code *logic* — everything is read
from environment variables here, with defaults that point at the reference.md §0–§1
values.  Every key is overridable via env so the sweep can be re-pointed without
editing code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Repo root = parent of the ``sweep`` package directory.
_PKG_DIR = Path(__file__).resolve().parent
_REPO_DIR = _PKG_DIR.parent

# --- defaults (reference.md §0–§1) -----------------------------------------
# These are *defaults only*.  Env vars override every one of them.
_DEFAULT_MODEL_PATH = (
    "/data/MyProject/side/evolve/aig/.cache/ct2_models/whisper-large-v3-turbo"
)
_DEFAULT_MANIFEST = str(_PKG_DIR / "data" / "manifest.tsv")
_DEFAULT_STUDY_DB = str(_PKG_DIR / "results" / "study.db")

# reference.md §1 runtime env (LD_PRELOAD/offline) — defaults; override via env.
_DEFAULT_LD_PRELOAD = (
    "/usr/lib/x86_64-linux-gnu/libstdc++.so.6:"
    "/data/MyProject/stt/aig_mvp/CTranslate2/build-kenlm/libctranslate2.so.4.7.2"
)

# ct2-runner eval_cli default 6-phrase hallucination set (reference parity).
_DEFAULT_HALLU_PHRASES = (
    "시청해 주셔서 감사합니다",
    "구독과 좋아요",
    "감사합니다 감사합니다",
    "한글자막 by",
    "다음 영상에서",
    "MBC 뉴스",
)

# Data source roots for build_manifest (the real disk layout differs from the
# canonical "<id>_l.wav + same-stem .txt in one folder" — wav and ref live in
# separate trees here, so both are configurable).
_HOME = Path(os.path.expanduser("~"))
# wav and ref live in separate trees, each with per-date subfolders
# (AIG_녹취반출_<date>/). Only the _l (상담사/agent) channel is swept; a row is
# emitted only when both the _l.wav and the _l.txt label exist (paired).
_DEFAULT_WAV_ROOT = str(_HOME / "MyProject/stt/aig/stt-engine/shared/debug/input")
_DEFAULT_REF_ROOT = str(_HOME / "MyProject/stt/aig/stt-engine/shared/annotations")
_DATES = ("20250704", "20250715", "20250813")
_DEFAULT_CHANNELS = ("l",)


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _split(value: str) -> tuple[str, ...]:
    return tuple(p for p in (s.strip() for s in value.split("|")) if p)


@dataclass(frozen=True)
class Config:
    """Resolved sweep configuration (one per process)."""

    model_path: str
    manifest_path: str
    study_db: str
    device: str
    compute_type: str
    hallu_phrases: tuple[str, ...]

    # data layout for manifest building
    wav_root: str
    ref_root: str
    dates: tuple[str, ...]
    channels: tuple[str, ...]

    # CER scoring backend (in-process; the evaluating-cer HTTP API is not used):
    #   "judge" (default eval-of-record) | "jiwer" (legacy reference) |
    #   "evaluator_lib" (canonical evaluator as a library, planned)
    cer_backend: str

    # reference-signal thresholds (objective.py) — ADVISORY only: exceeding them
    # sets `guardrail_flag` for tie-break/analysis, never prunes a trial (design.md §6)
    hallu_max: float
    repeat_max: float
    cer_tie_margin: float

    # objective output behaviour
    align_supported: bool

    def study_storage(self) -> str:
        """Optuna SQLite storage URI."""
        return f"sqlite:///{self.study_db}"


def load_config() -> Config:
    """Build a :class:`Config` from the environment (with reference.md defaults)."""
    hallu_env = os.environ.get("HALLU_PHRASES")
    hallu = _split(hallu_env) if hallu_env else _DEFAULT_HALLU_PHRASES

    dates_env = os.environ.get("MANIFEST_DATES")
    dates = _split(dates_env) if dates_env else _DATES

    channels_env = os.environ.get("CHANNELS")
    channels = _split(channels_env) if channels_env else _DEFAULT_CHANNELS

    return Config(
        model_path=_env("MODEL_PATH", _DEFAULT_MODEL_PATH),
        manifest_path=_env("MANIFEST_PATH", _DEFAULT_MANIFEST),
        study_db=_env("STUDY_DB", _DEFAULT_STUDY_DB),
        device=_env("DEVICE", "cuda"),
        compute_type=_env("COMPUTE_TYPE", "float16"),
        hallu_phrases=hallu,
        wav_root=_env("WAV_ROOT", _DEFAULT_WAV_ROOT),
        ref_root=_env("REF_ROOT", _DEFAULT_REF_ROOT),
        dates=dates,
        channels=channels,
        cer_backend=_env("CER_BACKEND", "judge"),
        hallu_max=float(_env("HALLU_MAX", "0.15")),
        repeat_max=float(_env("REPEAT_MAX", "0.15")),
        cer_tie_margin=float(_env("CER_TIE_MARGIN", "0.002")),
        align_supported=_env("ALIGN_SUPPORTED", "0") == "1",
    )


# Convenience: ``ld_preload`` default for scripts/docs (not auto-applied).
LD_PRELOAD_DEFAULT = _DEFAULT_LD_PRELOAD
