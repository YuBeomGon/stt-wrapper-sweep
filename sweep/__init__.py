"""Bayesian hyperparameter sweep for the whisper-lm-fusion STT decode pipeline.

Scope = pure decoding control surface (fusion OFF).  See ``docs/sweep_design.md``
(WHAT/WHY) and ``docs/implementation_plan.md`` (HOW).  Nothing here owns runtime
endpoints or paths — those live in :mod:`sweep.config`, read from env vars.
"""

from __future__ import annotations

__version__ = "0.1.0"
