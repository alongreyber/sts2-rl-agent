"""Train a MaskablePPO agent on STS2 combat.

Usage:
    pip install "sts2-rl-agent[train]"
    python scripts/train_combat.py

Requires: stable-baselines3, sb3-contrib, torch
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
import sys
import time
from pathlib import Path

import numpy as np


def make_env(seed: int = 0, observation_version: int = 3):
    """Create a single STS2CombatEnv."""
    from sts2_env.gym_env.combat_env import STS2CombatEnv

    def _init():
        env = STS2CombatEnv(observation_version=observation_version)
        env.reset(seed=seed)
        return env

    return _init


def train(args):
    try:
        from sb3_contrib import MaskablePPO
        from stable_baselines3.common.vec_env import SubprocVecEnv
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.monitor import Monitor
        import torch
    except ImportError:
        print("Training requires sb3-contrib and stable-baselines3.")
        print("Install with: pip install 'sts2-rl-agent[train]'")
        sys.exit(1)

    from sts2_env.gym_env.combat_env import STS2CombatEnv

    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)

    print(f"Training MaskablePPO on STS2 combat")
    print(f"  n_envs:          {args.n_envs}")
    print(f"  total_timesteps: {args.total_timesteps}")
    print(f"  learning_rate:   {args.lr}")
    print(f"  batch_size:      {args.batch_size}")
    print(f"  output_dir:      {args.output_dir}")
    print()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    def make_masked_env(seed: int):
        def _init():
            env = STS2CombatEnv(
                observation_version=args.observation_version
            )
            env.reset(seed=seed)
            return Monitor(env)
        return _init

    # Create vectorized envs
    train_env = SubprocVecEnv(
        [make_masked_env(i) for i in range(args.n_envs)],
        start_method="spawn"
    )

    policy_kwargs = {}
    if args.card_embeddings:
        from sts2_env.gym_env.card_embedding_policy import CardEmbeddingExtractor
        policy_kwargs["features_extractor_class"] = CardEmbeddingExtractor

    # Create model
    model = MaskablePPO(
        "MlpPolicy",
        train_env,
        seed=args.seed,
        policy_kwargs=policy_kwargs,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=args.ent_coef,
        verbose=1,
        tensorboard_log=args.tensorboard_logdir or str(output_dir / "tb_logs"),
    )

    class FixedEvaluationCallback(BaseCallback):
        """Evaluate identical fights without consuming training environment RNG."""

        def __init__(self):
            super().__init__()
            self.next_eval = args.eval_freq
            self.best_reward = -float("inf")

        def _on_step(self):
            if self.num_timesteps >= self.next_eval:
                stats = evaluate(self.model, args.eval_episodes, args.eval_seed)
                for name, value in stats.items():
                    self.logger.record(f"eval/{name}", value)
                self.logger.dump(self.num_timesteps)
                with (output_dir / "evaluations.jsonl").open("a") as log:
                    log.write(json.dumps({"timesteps": self.num_timesteps, **stats}) + "\n")
                if stats["mean_reward"] > self.best_reward:
                    self.best_reward = stats["mean_reward"]
                    self.model.save(str(output_dir / "best_model"))
                while self.next_eval <= self.num_timesteps:
                    self.next_eval += args.eval_freq
            return True

    eval_callback = FixedEvaluationCallback()

    # Train
    start = time.perf_counter()
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=eval_callback,
        tb_log_name=Path(args.output_dir).name,
        progress_bar=True,
        log_interval=args.log_interval
    )
    elapsed = time.perf_counter() - start

    # Save final model
    final_path = str(output_dir / "final_model")
    model.save(final_path)
    from sts2_env.gym_env.observation_versions import schema
    SCHEMA_SHA256=schema(args.observation_version).SCHEMA_SHA256 if args.observation_version>=2 else None
    Path(final_path+'.observation.json').write_text(json.dumps({'version':args.observation_version,
        'size':model.observation_space.shape[0],'schema_sha256':SCHEMA_SHA256},indent=2))
    print(f"\nTraining complete in {elapsed:.1f}s")
    print(f"Final model saved to: {final_path}")
    print(f"Best model saved to: {output_dir / 'best_model'}")

    # Quick evaluation
    print("\n--- Final Evaluation ---")
    evaluate(model, n_episodes=args.final_eval_episodes, seed=args.eval_seed)

    train_env.close()


def evaluate(model, n_episodes: int = 100, seed: int = 10000):
    """Test deterministic actions on the same seeded fights each time."""
    from sts2_env.gym_env.combat_env import STS2CombatEnv
    from sts2_env.gym_env.observation_versions import version_for_shape

    env = STS2CombatEnv(observation_version=version_for_shape(model.observation_space.shape))
    rewards, lengths, wins = [], [], 0
    try:
        for ep in range(n_episodes):
            print(f"Evaluation fight {ep + 1}/{n_episodes}, seed {seed + ep}", flush=True)
            obs, _ = env.reset(seed=seed + ep)
            total, length = 0.0, 0
            while True:
                action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(int(action))
                total += reward
                length += 1
                if terminated or truncated:
                    wins += int(terminated and env.combat.player_won)
                    break
            print(f"  {length} actions, reward {total:.3f}, truncated={truncated}", flush=True)
            rewards.append(total)
            lengths.append(length)
    finally:
        env.close()
    stats = {"mean_reward": float(np.mean(rewards)), "win_rate": wins / n_episodes,
             "mean_ep_length": float(np.mean(lengths))}
    print(f"Evaluation ({n_episodes} fights): win rate {stats['win_rate']:.1%}, "
          f"reward {stats['mean_reward']:.3f}")
    return stats


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train MaskablePPO on STS2 combat")
    parser.add_argument("--total-timesteps", type=int, default=30_000_000,
                        help="Total training timesteps (default: 30000000)")
    parser.add_argument("--n-envs", type=int, default=16,
                        help="Number of parallel environments (default: 16)")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Learning rate (default: 3e-4)")
    parser.add_argument("--batch-size", type=int, default=4096,
                        help="Minibatch size (default: 4096)")
    parser.add_argument("--n-steps", type=int, default=1024,
                        help="Steps per rollout per env (default: 1024)")
    parser.add_argument("--n-epochs", type=int, default=4,
                        help="PPO epochs per update (default: 4)")
    parser.add_argument("--gamma", type=float, default=0.99,
                        help="Discount factor (default: 0.99)")
    parser.add_argument("--ent-coef", type=float, default=0.01,
                        help="Entropy coefficient (default: 0.01)")
    parser.add_argument("--eval-freq", type=int, default=262144,
                        help="Evaluate every N total transitions (default: 262144)")
    parser.add_argument("--eval-episodes", type=int, default=15,
                        help="Episodes per evaluation (default: 15)")
    parser.add_argument("--output-dir", type=str, default="output/combat_ppo",
                        help="Output directory (default: output/combat_ppo)")
    parser.add_argument('--observation-version', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--preset", choices=("baseline", "iterate"), default="baseline")
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-seed", type=int, default=10000)
    parser.add_argument("--final-eval-episodes", type=int, default=100)
    parser.add_argument("--torch-threads", type=int)
    parser.add_argument("--tensorboard-logdir", help="Shared directory for comparing runs")
    parser.add_argument("--run-name", help="Experiment label; creates a unique output subdirectory")
    parser.add_argument("--card-embeddings", action="store_true")
    preliminary, _ = parser.parse_known_args(argv)
    if preliminary.preset == "iterate":
        parser.set_defaults(total_timesteps=500_000, eval_freq=65_536, log_interval=1)
    args = parser.parse_args(argv)
    if args.card_embeddings and args.observation_version != 3:
        parser.error("--card-embeddings requires --observation-version 3")
    for name in ("total_timesteps", "n_envs", "batch_size", "n_steps", "n_epochs",
                 "eval_freq", "eval_episodes", "final_eval_episodes", "log_interval"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.torch_threads is not None and args.torch_threads <= 0:
        parser.error("--torch-threads must be positive")
    if args.preset == "iterate" or args.run_name:
        label = args.run_name or "iterate"
        if Path(label).name != label or label in (".", ".."):
            parser.error("--run-name must be a single directory name")
        base = Path(args.output_dir)
        args.tensorboard_logdir = args.tensorboard_logdir or str(base / "tb_logs")
        args.output_dir = str(base / "experiments" / f"{label}-{datetime.now():%Y%m%d-%H%M%S-%f}")
    return args


def main():
    train(parse_args())


if __name__ == "__main__":
    main()
