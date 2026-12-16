import pytest

from sts2_env.core.enums import PowerId
from sts2_env.gym_env.combat_env import STS2CombatEnv


@pytest.mark.parametrize('operation', ['gain', 'spend'])
def test_star_hooks_can_change_power_dictionary(operation):
    env = STS2CombatEnv()
    env.reset(seed=0)
    combat = env.combat
    owner = combat.player
    combat.gain_stars(owner, 5)
    calls = []

    class Added:
        def on_stars_gained(self, *args):
            calls.append('added')
        on_stars_spent = on_stars_gained

    class Mutating:
        def on_stars_gained(self, *args):
            calls.append('original')
            owner.powers.pop(PowerId.STRENGTH)
            owner.powers[PowerId.DEXTERITY] = Added()
        on_stars_spent = on_stars_gained

    owner.powers.clear()
    owner.powers[PowerId.STRENGTH] = Mutating()
    if operation == 'gain':
        combat.gain_stars(owner, 2)
        expected = 7
    else:
        assert combat.spend_stars(owner, 2) == 2
        expected = 3
    assert calls == ['original']
    assert owner.stars == expected
    assert combat.combat_player_state_for(owner).stars == expected
    env.close()
