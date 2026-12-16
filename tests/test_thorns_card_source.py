from sts2_env.cards.factory import create_card
from sts2_env.core.enums import CardId, PowerId, ValueProp
from sts2_env.gym_env.combat_env import STS2CombatEnv


def test_omnislice_does_not_make_thorns_retaliate_recursively():
    env = STS2CombatEnv()
    env.reset(seed=0)
    combat = env.combat
    enemy = combat.enemies[0]
    combat.player.apply_power(PowerId.THORNS, 2)
    enemy.apply_power(PowerId.THORNS, 3)
    combat.player.block = enemy.block = 0
    player_hp, enemy_hp = combat.player.current_hp, enemy.current_hp
    card = create_card(CardId.OMNISLICE)
    combat._active_card_source = card
    combat.deal_damage(dealer=combat.player, target=enemy, amount=1,
                       props=ValueProp.UNPOWERED)
    assert combat.player.current_hp == player_hp - 3
    assert enemy.current_hp == enemy_hp - 1
    assert combat.active_card_source is card
    env.close()
