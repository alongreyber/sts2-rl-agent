"""Reward calculation."""

from __future__ import annotations

from sts2_env.core.combat import CombatState


def compute_reward(combat: CombatState) -> float:
    """Return +1 for victory, -1 for defeat, and zero during combat."""
    if combat.is_over:
        return 1.0 if combat.player_won else -1.0
    return 0.0
