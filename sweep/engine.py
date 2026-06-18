"""Engine boot: ``wlf.load(...)`` ONCE per process, fusion OFF.

The engine is expensive to boot and must be reused across every trial.  Fusion is
off (``lm_path`` is never passed; ``DecodeOptions.lm_enabled`` stays False too — see
search_space.py for the request-side guarantee).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from sweep.config import Config, load_config

if TYPE_CHECKING:  # avoid importing the heavy engine at module import time
    from whisper_lm_fusion import Engine

_ENGINE: "Optional[Engine]" = None


def build_engine(cfg: Optional[Config] = None) -> "Engine":
    """Boot a :class:`whisper_lm_fusion.Engine` once and cache it for the process.

    Fusion is OFF: ``lm_path`` is not passed to ``load()``.  Subsequent calls return
    the same cached engine (re-booting per trial is forbidden — design.md §4).
    """
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE

    cfg = cfg or load_config()
    import whisper_lm_fusion as wlf  # imported lazily so non-GPU tests can mock it

    _ENGINE = wlf.load(
        cfg.model_path,
        lm_path=None,  # fusion OFF
        backend="ct2",
        device=cfg.device,
        compute_type=cfg.compute_type,
    )
    return _ENGINE


def reset_engine() -> None:
    """Drop the cached engine (used by tests / explicit reload)."""
    global _ENGINE
    _ENGINE = None
