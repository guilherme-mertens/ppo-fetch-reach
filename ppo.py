import numpy as np
import torch
from torch.nn import functional as F
import torch.nn as nn

from actor import Actor
from critic import Critic
from env import RobotFetchPush, RolloutBatch


class RunningNormalizer:
    """
    Tracks a running mean and variance to normalize observations online.
    Uses Welford's online algorithm for numerical stability.
    """

    def __init__(self, obs_dim: int, eps: float = 1e-8, clip: float = 10.0):
        self.mean = np.zeros(obs_dim, dtype=np.float64)
        self.var = np.ones(obs_dim, dtype=np.float64)
        self.count = 0
        self.eps = eps
        self.clip = clip

    def update(self, obs_batch: np.ndarray):
        """
        Update running mean and variance from a new batch using Welford's algorithm.
        Call once per rollout batch, before normalizing (guide §1).

        obs_batch: (N, obs_dim)
        """
        batch_count = len(obs_batch)
        batch_mean = obs_batch.mean(axis=0)
        batch_var = obs_batch.var(axis=0)
        total = self.count + batch_count
        delta = batch_mean - self.mean
        self.mean = self.mean + delta * batch_count / total
        self.var = (
            self.var * self.count
            + batch_var * batch_count
            + delta ** 2 * self.count * batch_count / total
        ) / total
        self.count = total

    def normalize(self, obs: np.ndarray) -> torch.Tensor:
        """
        Normalize obs with running stats, clip to [-clip, clip], return float32 tensor.

        obs: (B, obs_dim) or (obs_dim,)
        returns: same shape, dtype float32
        """
        norm = (obs - self.mean) / (np.sqrt(self.var) + self.eps)
        norm = np.clip(norm, -self.clip, self.clip)
        return torch.tensor(norm, dtype=torch.float32)

    def state_dict(self) -> dict:
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": self.count}

    def load_state_dict(self, state: dict):
        self.mean = state["mean"].copy()
        self.var = state["var"].copy()
        self.count = state["count"]


class PPO:

    def __init__(self, actor: Actor, critic: Critic, env: RobotFetchPush, train_config: dict, device: torch.device):
        self.actor = actor.to(device)
        self.critic = critic.to(device)
        self.env = env
        self.cfg = train_config
        self.device = device

        self.actor_optimizer = torch.optim.Adam(actor.parameters(), lr=train_config["lr_actor"])
        self.critic_optimizer = torch.optim.Adam(critic.parameters(), lr=train_config["lr_critic"])
        self.normalizer = RunningNormalizer(train_config.get("obs_dim", 28))

    def update(self, batch: RolloutBatch) -> dict:
        """
        Run PPO update over the collected rollout batch.
        Performs multiple epochs of minibatch gradient steps on actor and critic.
        Returns a dict of logged metrics for this update.
        """
        obs        = self.normalizer.normalize(batch.obs).to(self.device)           # (N, obs_dim)
        actions    = torch.tensor(batch.actions,    dtype=torch.float32).to(self.device)  # (N, action_dim)
        returns    = torch.tensor(batch.returns,    dtype=torch.float32).to(self.device)  # (N,)
        old_lps    = torch.tensor(batch.log_probs,  dtype=torch.float32).to(self.device)  # (N,)
        advantages = torch.tensor(batch.advantages, dtype=torch.float32).to(self.device)  # (N,)

        advantages = self._normalize_advantages(advantages)

        N = len(obs)
        minibatch_size = self.cfg["minibatch_size"]
        metrics = {"policy_loss": [], "value_loss": [], "entropy": [], "kl": [], "clip_frac": []}

        for _ in range(self.cfg["num_epochs"]):
            indices = torch.randperm(N)

            for start in range(0, N, minibatch_size):
                idx = indices[start : start + minibatch_size]

                mb_obs        = obs[idx]
                mb_actions    = actions[idx]
                mb_returns    = returns[idx]
                mb_old_lps    = old_lps[idx]
                mb_advantages = advantages[idx]

                new_lps                = self.actor.get_log_prob(mb_obs, mb_actions)    # (B,)
                entropy                = self.actor.get_entropy(mb_obs).mean()          # scalar
                policy_loss, clip_frac = self._compute_policy_loss(new_lps, mb_old_lps, mb_advantages)
                values_pred            = self.critic(mb_obs).squeeze(-1)                # (B,)
                value_loss             = self._compute_value_loss(values_pred, mb_returns)
                actor_loss = policy_loss - self.cfg["ent_coef"] * entropy
                critic_loss = value_loss

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg["max_grad_norm"])
                self.actor_optimizer.step()

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg["max_grad_norm"])
                self.critic_optimizer.step()

                with torch.no_grad():
                    kl = (mb_old_lps - new_lps).mean().item()

                metrics["policy_loss"].append(policy_loss.item())
                metrics["value_loss"].append(value_loss.item())
                metrics["entropy"].append(entropy.item())
                metrics["kl"].append(kl)
                metrics["clip_frac"].append(clip_frac.item())

        return {k: float(np.mean(v)) for k, v in metrics.items()}

    def _normalize_advantages(self, advantages: torch.Tensor) -> torch.Tensor:
        """
        Normalize advantages to zero mean and unit variance (guide §1).

        advantages: (N,)
        returns:    (N,)
        """
        return (advantages - advantages.mean()) / (advantages.std() + self.cfg.get("eps", 1e-8))

    def _compute_policy_loss(
        self,
        log_probs_new: torch.Tensor,
        log_probs_old: torch.Tensor,
        advantages: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        PPO clipped policy objective (guide §9).

        log_probs_new: (B,)  log π_θ(a|s) under current policy
        log_probs_old: (B,)  log π_θ_old(a|s) stored at rollout time
        advantages:    (B,)  normalized GAE advantages

        returns: (policy_loss scalar, clip_fraction scalar)
        """
        ratio = (log_probs_new - log_probs_old).exp()
        clip_eps = self.cfg.get("clip_epsilon", 0.2)
        clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps)
        policy_loss =  -torch.min(ratio * advantages, clipped * advantages).mean()
        clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean()
        return policy_loss, clip_frac

    def _compute_value_loss(
        self,
        values_pred: torch.Tensor,
        returns: torch.Tensor,
    ) -> torch.Tensor:
        """
        MSE loss between predicted values and GAE returns (guide §9).

        values_pred: (B,)
        returns:     (B,)
        returns:     scalar loss
        """
        return F.mse_loss(values_pred, returns)

    def evaluate(self, num_episodes: int) -> dict:
        """
        Run deterministic evaluation episodes using mu (no sampling).
        Called periodically during training to track policy quality (guide §2).
        Returns mean_return, std_return, success_rate, mean_episode_length.
        """
        episode_returns = []
        episode_lengths = []
        successes = []

        self.actor.eval()
        with torch.no_grad():
            for _ in range(num_episodes):
                obs = self.env.reset()
                total_reward = 0.0
                steps = 0
                terminated = truncated = False

                while not (terminated or truncated):
                    obs_t = self.normalizer.normalize(obs).unsqueeze(0).to(self.device)  # (1, obs_dim)

                    mu, _ = self.actor(obs_t)
                    action = torch.tanh(mu).squeeze(0).cpu().numpy()

                    obs, reward, terminated, truncated, info = self.env.step(action)
                    total_reward += reward
                    steps += 1

                episode_returns.append(total_reward)
                episode_lengths.append(steps)
                # The environment sets info["is_success"] when the block reaches the goal
                successes.append(float(info.get("is_success", 0.0)))

        self.actor.train()

        returns_arr = np.array(episode_returns)
        return {
            "mean_return":    float(returns_arr.mean()),
            "std_return":     float(returns_arr.std()),
            "success_rate":   float(np.mean(successes)),
            "mean_ep_length": float(np.mean(episode_lengths)),
        }
