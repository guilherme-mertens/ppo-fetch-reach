import torch
import torch.nn as nn


class Critic(nn.Module):

    def __init__(self, obs_dim: int, hidden_dim: int, n_hidden_layers: int):
        """
        State-value network V(s).
        No activation on the final layer — value is unbounded (guide §5).
        """
        super().__init__()
        input_layer = nn.Linear(obs_dim, hidden_dim)
        layers = [input_layer, nn.Tanh()]
        for _ in range(n_hidden_layers):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])

        output_layer = nn.Linear(hidden_dim, 1)
        layers.append(output_layer)

        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        obs:     (B, obs_dim)
        returns: (B, 1)  — estimated state value, no final activation
        """
        return self.net(obs)
