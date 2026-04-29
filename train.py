import json
import math
import os
from pathlib import Path

import torch

from actor import Actor
from critic import Critic
from env import ACTION_DIM, RobotFetchPush, VecRobotFetchPush
from ppo import PPO
from visualization import create_tb_writer, log_train_metrics, log_eval_metrics


def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Trainer:

    def __init__(self, train_config: dict, env_config: dict):
        hidden_dim      = train_config["hidden_dim"]
        n_hidden_layers = train_config["n_hidden_layers"]

        self.device = _get_device()
        print(f"Using device: {self.device}")

        num_envs         = train_config.get("num_envs", 1)
        self.train_env   = VecRobotFetchPush(env_config, train_config, self.device, num_envs)
        self.eval_env    = RobotFetchPush(env_config, train_config, self.device)

        obs_dim = self.train_env.obs_dim
        self.actor  = Actor(obs_dim, ACTION_DIM, hidden_dim, n_hidden_layers)
        self.critic = Critic(obs_dim, hidden_dim, n_hidden_layers)
        self.ppo         = PPO(self.actor, self.critic, self.eval_env, train_config, self.device)

        self.cfg     = train_config
        self.env_cfg = env_config
        self.writer, run_id = create_tb_writer(train_config, env_config)

        self.checkpoint_dir = Path(train_config["checkpoint_dir"]) / train_config["experiment_name"] / run_id
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        (self.checkpoint_dir / "train_config.json").write_text(json.dumps(train_config, indent=2))
        (self.checkpoint_dir / "env_config.json").write_text(json.dumps(env_config, indent=2))

    def train(self, resume_from: str | None = None):
        """Main training loop: collect rollouts, update PPO, log metrics, eval and checkpoint."""
        start_update = 1
        self._best_success_rate = -1.0
        if resume_from is not None:
            start_update = self._load_checkpoint(resume_from) + 1
            print(f"Resuming from update {start_update}")

        total_updates       = self.cfg["total_updates"]
        eval_interval       = self.cfg["eval_interval"]
        checkpoint_interval = self.cfg["checkpoint_interval"]
        num_episodes  = self.cfg["num_episodes_per_update"]
        num_envs      = self.cfg.get("num_envs", 1)
        max_ep_steps  = self.env_cfg.get("max_episode_steps", 50)
        rollout_steps = math.ceil(num_episodes * max_ep_steps / num_envs)

        for update in range(start_update, total_updates + 1):
            batch = self.train_env.collect_rollouts(self.actor, self.critic, rollout_steps, self.ppo.normalizer)
            train_metrics = self.ppo.update(batch)
            self.ppo.normalizer.update(batch.obs)   # update stats after update, for next rollout

            log_train_metrics(self.writer, train_metrics, step=update)
            self._print_train(update, train_metrics)

            if update % eval_interval == 0:
                self._run_evaluation(update)

            if update % checkpoint_interval == 0:
                self._save_checkpoint(update, name="latest")

        self.train_env.close()
        self.eval_env.close()
        self.writer.close()
        print(f"Training complete. Checkpoints at: {self.checkpoint_dir}")

    def _run_evaluation(self, step: int):
        eval_metrics = self.ppo.evaluate(self.cfg["eval_episodes"])
        log_eval_metrics(self.writer, eval_metrics, step=step)
        print(
            f"  [eval @ {step:5d}]  "
            f"return={eval_metrics['mean_return']:+.2f} ± {eval_metrics['std_return']:.2f}  "
            f"success={eval_metrics['success_rate']:.1%}  "
            f"ep_len={eval_metrics['mean_ep_length']:.1f}"
        )
        if eval_metrics["success_rate"] > self._best_success_rate:
            self._best_success_rate = eval_metrics["success_rate"]
            self._save_checkpoint(step, name="best")
            print(f"  [ckpt] new best success rate {self._best_success_rate:.1%} → saved best")

    def _save_checkpoint(self, step: int, name: str):
        path = self.checkpoint_dir / name
        path.mkdir(exist_ok=True)
        torch.save(self.actor.state_dict(),                    path / "actor.pt")
        torch.save(self.critic.state_dict(),                   path / "critic.pt")
        torch.save(self.ppo.actor_optimizer.state_dict(),      path / "optimizer_actor.pt")
        torch.save(self.ppo.critic_optimizer.state_dict(),     path / "optimizer_critic.pt")
        torch.save(self.ppo.normalizer.state_dict(),           path / "normalizer.pt")
        (path / "step.txt").write_text(str(step))
        if name == "latest":
            print(f"  [ckpt] latest → {path}")

    def _load_checkpoint(self, path: str) -> int:
        p = Path(path)
        self.actor.load_state_dict(torch.load(p / "actor.pt",  weights_only=True))
        self.critic.load_state_dict(torch.load(p / "critic.pt", weights_only=True))
        if (p / "optimizer_actor.pt").exists():
            self.ppo.actor_optimizer.load_state_dict(
                torch.load(p / "optimizer_actor.pt", weights_only=True)
            )
            self.ppo.critic_optimizer.load_state_dict(
                torch.load(p / "optimizer_critic.pt", weights_only=True)
            )
        else:
            print("  [warn] no optimizer states found — Adam accumulators will reset")
        self.ppo.normalizer.load_state_dict(
            torch.load(p / "normalizer.pt", weights_only=False)
        )
        step = int((p / "step.txt").read_text()) if (p / "step.txt").exists() else int(p.name.split("_")[-1])
        print(f"Loaded checkpoint from {p} (step {step})")
        return step

    def _print_train(self, step: int, metrics: dict):
        if step % 10 == 0:
            print(
                f"[{step:5d}]  "
                f"policy={metrics['policy_loss']:+.4f}  "
                f"value={metrics['value_loss']:.4f}  "
                f"entropy={metrics['entropy']:.4f}  "
                f"kl={metrics['kl']:.4f}  "
                f"clip={metrics['clip_frac']:.2%}"
            )


if __name__ == "__main__":
    train_config = {
        "experiment_name":        "fetch-push-ppo-5",
        "hidden_dim":             128,
        "n_hidden_layers":        3,
        # PPO
        "gamma":                  0.99,
        "gae_lambda":             0.95,
        "clip_epsilon":           0.2,
        "value_coef":             0.5,
        "ent_coef":               0.1,
        "max_grad_norm":          0.5,
        # Optimizers
        "lr_actor":               1e-5,
        "lr_critic":              1e-5,
        # Update schedule
        "num_envs":               64,    # parallel envs for data collection
        "num_episodes_per_update": 64,  # logical episodes per update; rollout_steps derived automatically
        "num_epochs":             5,
        "minibatch_size":         128,
        "total_updates":          1000,
        # Evaluation & checkpointing
        "eval_interval":          20,
        "eval_episodes":          10,
        "checkpoint_interval":    20,
        "checkpoint_dir":         "checkpoints",
    }

    env_config = {
        "env_id":             "FetchPushDense-v4",
        "max_episode_steps":  150,
        "render_mode":        None,
    }

    resume_from = None # e.g. "checkpoints/fetch-push-ppo/<run_id>/step_000500"

    trainer = Trainer(train_config, env_config)
    trainer.train(resume_from=resume_from)
