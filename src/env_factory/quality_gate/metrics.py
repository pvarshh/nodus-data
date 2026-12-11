"""Unbiased pass@k estimator and SETA-Evol difficulty calibration targeting the 10-40% RL sweet spot."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict

from env_factory.core.types import DifficultyTier


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator from Chen et al. (Codex, 2021): 1 - C(n - c, k) / C(n, k).

    Requires n > 0, 0 <= c <= n, and 1 <= k <= n. Uses a numerically stable product
    to prevent float overflow on large n.
    """
    if isinstance(n, bool) or isinstance(c, bool) or isinstance(k, bool):
        raise TypeError("n, c, and k must be integers, not bool")
    if n <= 0:
        raise ValueError("n must be > 0")
    if not (0 <= c <= n):
        raise ValueError(f"c={c} must be in [0, n={n}]")
    if k <= 0:
        raise ValueError("k must be > 0")
    if k > n:
        raise ValueError(f"k={k} must be <= n={n} for unbiased pass@k estimation")
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    # Numerically stable equivalent of 1 - C(n - c, k) / C(n, k):
    # prod_{i=0}^{k-1} (n - c - i) / (n - i)
    fail_prob = 1.0
    for i in range(k):
        fail_prob *= (n - c - i) / (n - i)
    return 1.0 - fail_prob


def classify_difficulty(
    pass_rate: float,
    *,
    sweet_spot_min: float = 0.10,
    sweet_spot_max: float = 0.40,
) -> DifficultyTier:
    """Classify task difficulty into RL training buckets (default 10-40% GRPO sweet spot)."""
    if not math.isfinite(pass_rate) or not (0.0 <= pass_rate <= 1.0):
        raise ValueError(f"pass_rate={pass_rate} must be finite and in [0.0, 1.0]")
    if (
        not math.isfinite(sweet_spot_min)
        or not math.isfinite(sweet_spot_max)
        or not (0.0 <= sweet_spot_min <= sweet_spot_max <= 1.0)
    ):
        raise ValueError(
            f"Invalid sweet spot bounds: [{sweet_spot_min}, {sweet_spot_max}]"
        )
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
