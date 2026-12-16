import numpy as np

from sts2_env.core.selection import CardChoiceOption, PendingCardChoice
from sts2_env.gym_env.combat_env import STS2CombatEnv


def test_agent_selection_is_monotonic_and_requires_confirmation():
    env = STS2CombatEnv()
    env.reset(seed=0)
    cards = env.combat.hand[:3]
    resolved = []
    choice = PendingCardChoice('Pick two',
        [CardChoiceOption(c, 'hand') for c in cards],
        lambda selected: resolved.extend(selected), min_choices=2, max_choices=2)
    env.combat.pending_choice = choice
    assert not env.action_masks()[0]
    env.step(1)
    assert choice.selected_indices == {0}
    assert not env.action_masks()[1]
    assert not env.action_masks()[0]
    env.step(1)  # Even an explicitly supplied masked action cannot deselect.
    assert choice.selected_indices == {0}
    env.step(2)
    np.testing.assert_array_equal(np.flatnonzero(env.action_masks()), [0])
    env.step(0)
    assert env.combat.pending_choice is None
    assert resolved == cards[:2]
    env.close()


def test_optional_choice_can_confirm_early_and_simulator_can_still_toggle():
    env = STS2CombatEnv()
    env.reset(seed=0)
    choice = PendingCardChoice('Optional',
        [CardChoiceOption(c, 'hand') for c in env.combat.hand[:3]],
        lambda selected: None, allow_skip=True, min_choices=0, max_choices=3)
    env.combat.pending_choice = choice
    assert env.action_masks()[0]
    env.step(1)
    assert env.action_masks()[0]
    assert not env.action_masks()[1]
    assert choice.toggle(0)
    assert not choice.selected_indices
    env.close()
