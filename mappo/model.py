"""Recurrent MAPPO networks (proposal Section 6)."""
from __future__ import annotations

import torch
import torch.nn as nn

N_STATUS = 4


class Actor(nn.Module):
    """Shared-parameter actor: local obs + previous status probs -> MLP -> GRU ->
    action head (masked) and report-status head. Each agent keeps its own h."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64, gru: int = 128):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(obs_dim + N_STATUS, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.gru = nn.GRU(hidden, gru)
        self.pi = nn.Linear(gru, n_actions)
        self.status = nn.Linear(gru, N_STATUS)
        self.gru_size = gru
        nn.init.orthogonal_(self.pi.weight, gain=0.01)
        nn.init.zeros_(self.pi.bias)

    def forward(self, obs, prev_status, mask, h):
        """obs [T,B,D], prev_status [T,B,4], mask [T,B,A] bool, h [1,B,H]."""
        x = self.enc(torch.cat([obs, prev_status], dim=-1))
        y, h = self.gru(x, h)
        logits = self.pi(y).masked_fill(~mask, -1e9)
        return logits, self.status(y), h

    def initial_state(self, batch: int, device=None):
        return torch.zeros(1, batch, self.gru_size, device=device)


class Critic(nn.Module):
    """Centralized critic on the privileged full state + agent one-hot."""

    def __init__(self, state_dim: int, n_agents: int = 3, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + n_agents, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, state_agent):
        return self.net(state_agent).squeeze(-1)
