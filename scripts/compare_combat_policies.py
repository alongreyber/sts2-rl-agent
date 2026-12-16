"""Compare saved policies and their untrained initialization on held-out fights."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sb3_contrib import MaskablePPO
from sts2_env.gym_env.combat_env import STS2CombatEnv
from train_combat import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    parser.add_argument('--episodes', type=int, default=200)
    parser.add_argument('--seed', type=int, default=20000)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error('--episodes must be positive')
    config = json.loads((args.experiment / 'config.json').read_text())
    if set(range(args.seed, args.seed + args.episodes)) & set(range(config['eval_seed'], config['eval_seed'] + max(config['eval_episodes'], config['final_eval_episodes']))):
        parser.error('held-out seeds overlap training-time evaluation seeds')
    results = {'episodes': args.episodes, 'first_seed': args.seed, 'policies': {}}
    env = STS2CombatEnv(observation_version=config['observation_version'])
    try:
        policy_kwargs = {}
        if config.get("card_embeddings", False):
            from sts2_env.gym_env.card_embedding_policy import CardEmbeddingExtractor
            policy_kwargs["features_extractor_class"] = CardEmbeddingExtractor
        untrained = MaskablePPO('MlpPolicy', env, seed=config['seed'],
                                n_steps=config['n_steps'], batch_size=config['batch_size'],
                                learning_rate=config['lr'], n_epochs=config['n_epochs'],
                                gamma=config['gamma'], ent_coef=config['ent_coef'], policy_kwargs=policy_kwargs, device='cpu')
        for label, model in [('untrained', untrained),
                             ('best', MaskablePPO.load(args.experiment / 'best_model', device='cpu')),
                             ('final', MaskablePPO.load(args.experiment / 'final_model', device='cpu'))]:
            print(label, flush=True)
            results['policies'][label] = evaluate(model, args.episodes, args.seed)
    finally:
        env.close()
    output = args.output or args.experiment / 'held_out_evaluation.json'
    output.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
