import argparse
import json
from pathlib import Path

import numpy as np
import torch

from actor import Actor
from env import OBS_DIM, ACTION_DIM, RobotFetchPush
from ppo import RunningNormalizer


def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Evaluator:

    def __init__(self, checkpoint_path: str, num_episodes: int = 10):
        self.device = _get_device()
        print(f"Using device: {self.device}")

        p = Path(checkpoint_path)
        train_config, env_config = self._load_configs(p)

        env_config["render_mode"] = "human"

        hidden_dim      = train_config["hidden_dim"]
        n_hidden_layers = train_config["n_hidden_layers"]

        self.actor      = Actor(OBS_DIM, ACTION_DIM, hidden_dim, n_hidden_layers).to(self.device)
        self.normalizer = RunningNormalizer(train_config.get("obs_dim", OBS_DIM))
        self.env        = RobotFetchPush(env_config, train_config, self.device)
        self.num_episodes = num_episodes

        self._load_weights(p)
        self.actor.eval()

    def run(self):
        episode_returns = []
        episode_lengths = []
        successes = []

        print(f"\nRunning {self.num_episodes} episodes...\n")

        with torch.no_grad():
            for ep in range(1, self.num_episodes + 1):
                obs = self.env.reset()
                total_reward = 0.0
                steps = 0
                terminated = truncated = False

                while not (terminated or truncated):
                    action = self.env._compute_deterministic_action(self.actor, obs, self.normalizer)
                    obs, reward, terminated, truncated, info = self.env.step(action)
                    total_reward += reward
                    steps += 1

                success = float(info.get("is_success", 0.0))
                episode_returns.append(total_reward)
                episode_lengths.append(steps)
                successes.append(success)
                print(
                    f"  Episode {ep:3d}  "
                    f"return={total_reward:+.2f}  "
                    f"steps={steps:3d}  "
                    f"success={'yes' if success else 'no '}"
                )

        self.env.close()

        print(
            f"\nResults over {self.num_episodes} episodes:\n"
            f"  mean return : {np.mean(episode_returns):+.2f} ± {np.std(episode_returns):.2f}\n"
            f"  success rate: {np.mean(successes):.1%}\n"
            f"  mean ep len : {np.mean(episode_lengths):.1f}"
        )

    def _load_weights(self, p: Path):
        self.actor.load_state_dict(torch.load(p / "actor.pt", weights_only=True))
        self.normalizer.load_state_dict(torch.load(p / "normalizer.pt", weights_only=False))
        print(f"Loaded checkpoint from {p}")

    def _load_configs(self, checkpoint_path: Path) -> tuple[dict, dict]:
        # configs are saved one level above the checkpoint subdir (best/ or latest/)
        run_dir = checkpoint_path.parent
        train_cfg_path = run_dir / "train_config.json"
        env_cfg_path   = run_dir / "env_config.json"

        if train_cfg_path.exists():
            train_config = json.loads(train_cfg_path.read_text())
        else:
            print("[warn] train_config.json not found — using defaults (hidden_dim=128, n_hidden_layers=1)")
            train_config = {
                "hidden_dim": 128, "n_hidden_layers": 1, "obs_dim": OBS_DIM,
                "gamma": 0.99, "gae_lambda": 0.95,
            }

        if env_cfg_path.exists():
            env_config = json.loads(env_cfg_path.read_text())
        else:
            print("[warn] env_config.json not found — using defaults (FetchReachDense-v4)")
            env_config = {"env_id": "FetchReachDense-v4", "max_episode_steps": 50}

        return train_config, env_config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO robotics agent with rendering.")
    parser.add_argument(
        "checkpoint",
        type=str,
        help="Path to checkpoint directory, e.g. checkpoints/fetch-reach-ppo/<run_id>/best",
    )
    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation episodes (default: 10)")
    args = parser.parse_args()

    evaluator = Evaluator(args.checkpoint, num_episodes=args.episodes)
    evaluator.run()
