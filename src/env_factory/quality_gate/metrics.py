"""Unbiased pass@k estimator and SETA-Evol difficulty calibration targeting the 10-40% RL sweet spot."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict

from env_factory.core.types import DifficultyTier


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator from Chen et al. (Codex, 2021): 1 - C(n - c, k) / C(n, k)."""
    if n <= 0:
        raise ValueError("n must be > 0")
    if not (0 <= c <= n):
        raise ValueError(f"c={c} must be in [0, n={n}]")
    if k <= 0:
        raise ValueError("k must be > 0")
    k_eff = min(k, n)
    if c == 0:
        return 0.0
    if n - c < k_eff:
        return 1.0
    return 1.0 - (math.comb(n - c, k_eff) / math.comb(n, k_eff))


def classify_difficulty(
    pass_rate: float,
    *,
    sweet_spot_min: float = 0.10,
    sweet_spot_max: float = 0.40,
) -> DifficultyTier:
    """Classify task difficulty into RL training buckets (default 10-40% GRPO sweet spot)."""
    if pass_rate > sweet_spot_max:
        return DifficultyTier.TRIVIAL
    if pass_rate < sweet_spot_min:
        return DifficultyTier.TOO_HARD
    return DifficultyTier.SWEET_SPOT


def recommend_evolution_action(tier: DifficultyTier, pass_rate: float) -> str:
    """SETA-Evol-inspired evolution operator recommendation."""
    if tier == DifficultyTier.SWEET_SPOT:
        return "admit_and_context_shift"
    if tier == DifficultyTier.TRIVIAL:
        return "increase_difficulty"
    if pass_rate == 0.0:
        return "decrease_difficulty_or_inspect_bottleneck"
    return "decrease_difficulty"


class DifficultyCalibration(BaseModel):
    """Summary of multi-rollout baseline difficulty calibration."""

    model_config = ConfigDict(frozen=True)

    total_rollouts: int
    total_passes: int
    pass_rate: float
    pass_at_k: dict[int, float]
    tier: DifficultyTier
    in_sweet_spot: bool
    sweet_spot_range: tuple[float, float]
    evolution_action: str
    per_seed_pass_rates: dict[int, float]
