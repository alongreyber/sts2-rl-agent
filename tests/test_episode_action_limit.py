from sts2_env.gym_env.combat_env import STS2CombatEnv


def test_action_limit_stops_non_advancing_actions_and_resets():
    import pytest
    import gymnasium

    env = STS2CombatEnv(max_steps=3)
    env.reset(seed=0)
    # Simulate the action handler making no progress at all.
    env.combat.end_player_turn = lambda: None
    for index in range(3):
        _, reward, terminated, truncated, info = env.step(0)
        assert not terminated
        assert truncated == (index == 2)
    assert reward == -1
    assert info['truncation_reason'] == 'step_limit'
    with pytest.raises(gymnasium.error.ClosedEnvironmentError):
        env.step(0)
    env.reset(seed=0)
    assert env._episode_steps == 0
    assert not env.step(0)[3]
    env.close()
