import torch
import torch.nn as nn
from torch.distributions import Normal


class Actor(nn.Module):

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int, n_hidden_layers: int):
        """
        Gaussian actor for continuous actions.
        Outputs a state-dependent mean (mu) and a learned state-independent log_std.
        log_std is a standalone nn.Parameter, not a network output head (guide §5).
        """
        super().__init__()
        input_layer = nn.Linear(obs_dim, hidden_dim)
        layers = [input_layer, nn.Tanh()]
        for _ in range(n_hidden_layers):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])

        # No activation on the mu output head (guide §6)
        output_layer = nn.Linear(hidden_dim, action_dim)
        layers.append(output_layer)

        self.net = nn.Sequential(*layers)
        # -1.0 -> std ≈ 0.37; keeps actions well inside the tanh saturation zone at init
        self.log_std = nn.Parameter(torch.full((action_dim,), -1.0))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        obs: (B, obs_dim)
        returns: mu (B, action_dim), log_std (action_dim,) broadcast-compatible with mu
        """
        return self.net(obs), self.log_std.clamp(-5, 2)

    def get_log_prob(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        Log-probability of tanh-squashed actions under the current policy.

        actions are stored post-tanh (i.e. the values sent to the environment).
        We invert via atanh to recover the pre-squash Gaussian sample u, then apply
        the change-of-variables correction:
            log π(a|s) = log N(u | mu, std) - sum log(1 - a²)

        obs:     (B, obs_dim)
        actions: (B, action_dim)  — values in (-1, 1)
        returns: (B,)
        """
        mu, log_std = self.forward(obs)
        dist = Normal(mu, log_std.exp())
        a = actions.clamp(-1 + 1e-6, 1 - 1e-6)
        u = torch.atanh(a)
        return dist.log_prob(u).sum(dim=-1) - torch.log(1 - a**2 + 1e-6).sum(dim=-1)

    def get_entropy(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Closed-form Gaussian entropy as the entropy bonus term.

        The true squashed entropy is H[u] − E[log(1 − tanh²(u))], where the
        correction is ≥ 0, so this is an upper bound. The approximation is standard
        (matches SB3) and has zero variance, which is preferable for a regularizer.

        obs:     (B, obs_dim)
        returns: (B,)  — entropy summed over action dims
        """
        mu, log_std = self.forward(obs)
        return Normal(mu, log_std.exp()).entropy().sum(dim=-1)
