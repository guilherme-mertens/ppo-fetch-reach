from dataclasses import dataclass

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
from torch.distributions import Normal

gym.register_envs(gymnasium_robotics)


Float32Array = npt.NDArray[np.float32]
Float64Array = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

ACTION_DIM = 4


@dataclass
class RolloutBatch:
    obs:        Float64Array  # (N, obs_dim)
    actions:    Float32Array  # (N, 4)
    rewards:    Float32Array  # (N,)
    next_obs:   Float64Array  # (N, obs_dim)
    dones:      BoolArray     # (N,)
    values:     Float32Array  # (N,)
    log_probs:  Float32Array  # (N,)
    advantages: Float32Array  # (N,)
    returns:    Float32Array  # (N,)


class RobotFetchPush:

    def __init__(self, env_config: dict, train_config: dict, device: torch.device):
        self.env = gym.make(
            env_config.get("env_id", "FetchReachDense-v4"),
            max_episode_steps=env_config.get("max_episode_steps", 50),
            render_mode=env_config.get("render_mode", None),
        )
        self.train_config = train_config
        self.device = device
        self.obs_dim = len(self.reset())

    def reset(self) -> Float64Array:
        obs, _ = self.env.reset()
        # (10,) + (3,) -> (13,)
        return np.concatenate([obs["observation"], obs["desired_goal"]])

    def step(self, action: Float32Array) -> tuple[Float64Array, float, bool, bool, dict]:
        obs_dict, reward, terminated, truncated, info = self.env.step(action)
        # (10,) + (3,) -> (13,)
        obs = np.concatenate([obs_dict["observation"], obs_dict["desired_goal"]])
        return obs, reward, terminated, truncated, info

    def seed(self, seed: int):
        self.env.reset(seed=seed)

    def render(self):
        """Render one frame. Returns an RGB array if render_mode='rgb_array', else None."""
        return self.env.render()

    def close(self):
        self.env.close()

    def collect_rollouts(
        self,
        actor_network: nn.Module,
        critic_network: nn.Module,
        num_episodes: int,
        normalizer,
    ) -> RolloutBatch:
        """Run the policy for num_episodes and return the batch for PPO training."""
        full = self._empty_collection()

        for _ in range(num_episodes):
            episode = self._empty_collection()
            obs = self.reset()
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action, log_prob = self._compute_action(actor_network, obs, normalizer)
                value = self._compute_value(critic_network, obs, normalizer)
                next_obs, reward, terminated, truncated, _ = self.step(action)

                episode["obs"].append(obs)
                episode["actions"].append(action)
                episode["rewards"].append(reward)
                episode["next_obs"].append(next_obs)
                episode["dones"].append(terminated or truncated)
                episode["log_probs"].append(log_prob)
                episode["values"].append(value)

                obs = next_obs

            bootstrap = (
                self._compute_value(critic_network, next_obs, normalizer)
                if truncated and not terminated else 0.0
            )
            episode = self._compute_returns_and_advantage(episode, bootstrap)

            for key in full:
                full[key].extend(episode[key])

        return RolloutBatch(
            obs=np.array(full["obs"],        dtype=np.float64),
            actions=np.array(full["actions"],    dtype=np.float32),
            rewards=np.array(full["rewards"],    dtype=np.float32),
            next_obs=np.array(full["next_obs"],   dtype=np.float64),
            dones=np.array(full["dones"],      dtype=np.bool_),
            values=np.array(full["values"],     dtype=np.float32),
            log_probs=np.array(full["log_probs"],  dtype=np.float32),
            advantages=np.array(full["advantages"], dtype=np.float32),
            returns=np.array(full["returns"],    dtype=np.float32),
        )


    def _compute_deterministic_action(
        self, actor_network: nn.Module, obs: Float64Array, normalizer
    ) -> Float32Array:
        """Use tanh(mu) as the deterministic action — no sampling."""
        with torch.no_grad():
            obs_tensor = self._prepare_obs(obs, normalizer)
            mu, _ = actor_network(obs_tensor)           # (1, 4)
        return torch.tanh(mu).squeeze(0).cpu().numpy()  # (4,)

    def _compute_returns_and_advantage(self, episode: dict, bootstrap_value: float) -> dict:
        """Compute GAE advantages and discounted returns for one episode."""
        gamma = self.train_config["gamma"]
        lam = self.train_config["gae_lambda"]

        rewards = episode["rewards"]
        values = episode["values"]
        T = len(rewards)

        advantages = np.zeros(T, dtype=np.float32)
        gae = 0.0

        for t in reversed(range(T)):
            next_value = values[t + 1] if t + 1 < T else bootstrap_value
            delta = rewards[t] + gamma * next_value - values[t]
            gae = delta + gamma * lam * gae
            advantages[t] = gae

        # (T,)
        returns = advantages + np.array(values, dtype=np.float32)

        episode["advantages"] = advantages.tolist()
        episode["returns"] = returns.tolist()
        return episode

    def _compute_action(
        self, actor_network: nn.Module, obs: Float64Array, normalizer
    ) -> tuple[Float32Array, float]:
        """
        Sample from a tanh-squashed Gaussian policy.

        Samples pre-squash u ~ N(mu, std), squashes to a = tanh(u) ∈ (-1, 1),
        and computes the corrected log-prob via the change-of-variables formula:
            log π(a|s) = log N(u | mu, std) - sum log(1 - a²)

        Storing the post-tanh action and this log-prob keeps rollout and update
        densities consistent (get_log_prob inverts via atanh and applies the same correction).
        """
        with torch.no_grad():
            obs_tensor = self._prepare_obs(obs, normalizer)  # (1, 13)
            mu, log_std = actor_network(obs_tensor)           # (1, 4), (4,)
            dist = Normal(mu, log_std.exp())
            u = dist.sample()                                 # (1, 4) pre-squash
            a = torch.tanh(u)                                 # (1, 4) ∈ (-1, 1)
            log_prob = dist.log_prob(u).sum(dim=-1) - torch.log(1 - a**2 + 1e-6).sum(dim=-1)

        return a.squeeze(0).cpu().numpy(), log_prob.item()

    def _compute_value(self, critic_network: nn.Module, obs: Float64Array, normalizer) -> float:
        with torch.no_grad():
            obs_tensor = self._prepare_obs(obs, normalizer)  # (1, 13)
            value = critic_network(obs_tensor)                # (1, 1) or (1,)
        return value.item()

    def _prepare_obs(self, obs: Float64Array, normalizer) -> torch.Tensor:
        # (13,) -> (1, 13) normalized and on device
        return normalizer.normalize(obs).unsqueeze(0).to(self.device)

    def _empty_collection(self) -> dict:
        return {
            "obs": [], "actions": [], "rewards": [], "next_obs": [],
            "dones": [], "log_probs": [], "values": [], "advantages": [], "returns": [],
        }


class VecRobotFetchPush:
    """Vectorized environment for parallel rollout collection.

    Wraps N copies of the env; actor and critic are called once per step with a
    batch of N observations, which is the main speedup over the sequential version.
    Use RobotFetchPush for deterministic evaluation and the Evaluator script.
    """

    def __init__(self, env_config: dict, train_config: dict, device: torch.device, num_envs: int):
        self.num_envs = num_envs
        self.device = device
        self.train_config = train_config

        env_id    = env_config.get("env_id", "FetchReachDense-v4")
        max_steps = env_config.get("max_episode_steps", 50)

        def _make_env():
            return gym.make(env_id, max_episode_steps=max_steps)

        self.vec_env = gym.vector.SyncVectorEnv([_make_env for _ in range(num_envs)])
        obs_dict, _ = self.vec_env.reset()
        self._current_obs: Float64Array = self._process_obs(obs_dict)  # (N, obs_dim)
        self.obs_dim = self._current_obs.shape[-1]

    def collect_rollouts(
        self,
        actor_network: nn.Module,
        critic_network: nn.Module,
        rollout_steps: int,
        normalizer,
    ) -> RolloutBatch:
        """Collect rollout_steps steps across all N envs (total = rollout_steps * N transitions)."""
        T, N = rollout_steps, self.num_envs

        obs_buf       = np.empty((T, N, self.obs_dim), dtype=np.float64)
        actions_buf   = np.empty((T, N, ACTION_DIM),  dtype=np.float32)
        rewards_buf   = np.empty((T, N),              dtype=np.float32)
        next_obs_buf  = np.empty((T, N, self.obs_dim), dtype=np.float64)
        dones_buf     = np.empty((T, N),             dtype=np.bool_)
        values_buf    = np.empty((T, N),             dtype=np.float32)
        log_probs_buf = np.empty((T, N),             dtype=np.float32)
        bootstrap_buf = np.zeros((T, N),             dtype=np.float32)

        for t in range(T):
            obs = self._current_obs  # (N, OBS_DIM)

            actions, log_probs = self._compute_batch_actions(actor_network, obs, normalizer)
            values             = self._compute_batch_values(critic_network, obs, normalizer)

            obs_dict, rewards, terminated, truncated, infos = self.vec_env.step(actions)
            next_obs = self._process_obs(obs_dict)
            done     = terminated | truncated

            # Bootstrap values for episodes that ended due to time limit (not true termination)
            if truncated.any() and "final_observation" in infos:
                final_obs_arr = np.concatenate([
                    infos["final_observation"]["observation"],
                    infos["final_observation"]["desired_goal"],
                ], axis=-1)  # (N, OBS_DIM) — only valid where truncated[i]=True
                final_vals = self._compute_batch_values(critic_network, final_obs_arr, normalizer)
                bootstrap_buf[t] = np.where(truncated, final_vals, 0.0)

            obs_buf[t]       = obs
            actions_buf[t]   = actions
            rewards_buf[t]   = rewards.astype(np.float32)
            next_obs_buf[t]  = next_obs
            dones_buf[t]     = done
            values_buf[t]    = values
            log_probs_buf[t] = log_probs

            self._current_obs = next_obs

        # Value estimate for obs after the last step (for still-running episodes)
        final_values = self._compute_batch_values(critic_network, self._current_obs, normalizer)

        advantages_buf = self._compute_gae(rewards_buf, dones_buf, values_buf, final_values, bootstrap_buf)
        returns_buf    = advantages_buf + values_buf

        flat = T * N
        return RolloutBatch(
            obs=obs_buf.reshape(flat, self.obs_dim),
            actions=actions_buf.reshape(flat, ACTION_DIM),
            rewards=rewards_buf.reshape(flat),
            next_obs=next_obs_buf.reshape(flat, self.obs_dim),
            dones=dones_buf.reshape(flat),
            values=values_buf.reshape(flat),
            log_probs=log_probs_buf.reshape(flat),
            advantages=advantages_buf.reshape(flat),
            returns=returns_buf.reshape(flat),
        )

    def close(self):
        self.vec_env.close()

    def _process_obs(self, obs_dict: dict) -> Float64Array:
        return np.concatenate([obs_dict["observation"], obs_dict["desired_goal"]], axis=-1)

    def _compute_batch_actions(
        self, actor: nn.Module, obs_batch: Float64Array, normalizer
    ) -> tuple[Float32Array, Float32Array]:
        with torch.no_grad():
            obs_t = normalizer.normalize(obs_batch).to(self.device)  # (N, OBS_DIM)
            mu, log_std = actor(obs_t)
            dist = Normal(mu, log_std.exp())
            u = dist.sample()
            a = torch.tanh(u)
            log_prob = dist.log_prob(u).sum(dim=-1) - torch.log(1 - a**2 + 1e-6).sum(dim=-1)
        return a.cpu().numpy().astype(np.float32), log_prob.cpu().numpy().astype(np.float32)

    def _compute_batch_values(
        self, critic: nn.Module, obs_batch: Float64Array, normalizer
    ) -> Float32Array:
        with torch.no_grad():
            obs_t = normalizer.normalize(obs_batch).to(self.device)  # (N, OBS_DIM)
            values = critic(obs_t).squeeze(-1)                        # (N,)
        return values.cpu().numpy().astype(np.float32)

    def _compute_gae(
        self,
        rewards: np.ndarray,          # (T, N)
        dones: np.ndarray,            # (T, N) bool — terminated | truncated
        values: np.ndarray,           # (T, N)
        final_values: np.ndarray,     # (N,)   — V of obs after the rollout window
        bootstrap_values: np.ndarray, # (T, N) — V(final_obs) when truncated, else 0
    ) -> np.ndarray:                  # (T, N) advantages
        T, N  = rewards.shape
        gamma = self.train_config["gamma"]
        lam   = self.train_config["gae_lambda"]

        advantages = np.zeros((T, N), dtype=np.float32)
        gae        = np.zeros(N,      dtype=np.float32)

        for t in reversed(range(T)):
            # For done steps use the stored bootstrap (0 if terminated, V(s_T) if truncated).
            # For running steps, use the next stored value (or final_values at the window edge).
            if t == T - 1:
                next_val = np.where(dones[t], bootstrap_values[t], final_values)
            else:
                next_val = np.where(dones[t], bootstrap_values[t], values[t + 1])

            delta       = rewards[t] + gamma * next_val - values[t]
            gae         = delta + gamma * lam * (~dones[t]) * gae  # reset at episode boundaries
            advantages[t] = gae

        return advantages
