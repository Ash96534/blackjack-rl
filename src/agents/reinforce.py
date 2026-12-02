"""REINFORCE (Monte Carlo Policy Gradient) agent for Blackjack."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from agents.base import BaseAgent


class PolicyNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        logits = self.net(x)
        return torch.softmax(logits, dim=-1)


class REINFORCEAgent(BaseAgent):
    """REINFORCE policy gradient with baseline (state-value)."""

    def __init__(
        self,
        action_space_n: int = 2,
        seed: int = 42,
        lr: float = 1e-3,
        gamma: float = 1.0,
        hidden_dim: int = 128,
    ):
        super().__init__(action_space_n, seed)
        self.lr = lr
        self.gamma = gamma

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.state_dim = 3

        self.policy_net = PolicyNetwork(self.state_dim, action_space_n, hidden_dim).to(
            self.device
        )
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)

        # Episode buffer
        self.saved_log_probs: list[torch.Tensor] = []
        self.saved_rewards: list[float] = []
        self.saved_states: list[Tuple[int, int, int]] = []

    def _state_to_tensor(self, state: Tuple[int, int, int]) -> torch.Tensor:
        return torch.tensor(state, dtype=torch.float32, device=self.device)

    def act(self, state: Tuple[int, int, int], eval_mode: bool = False) -> int:
        state_t = self._state_to_tensor(state).unsqueeze(0)
        probs = self.policy_net(state_t)
        dist = torch.distributions.Categorical(probs)

        if eval_mode:
            action = probs.argmax(1).item()
        else:
            action = dist.sample().item()
            self.saved_log_probs.append(dist.log_prob(torch.tensor(action)))

        return action

    def learn(
        self,
        state: Tuple[int, int, int],
        action: int,
        reward: float,
        next_state: Tuple[int, int, int],
        done: bool,
    ) -> None:
        self.saved_rewards.append(reward)
        self.saved_states.append(state)
        if not done:
            return

        # Compute discounted returns
        returns = []
        G = 0.0
        for r in reversed(self.saved_rewards):
            G = r + self.gamma * G
            returns.insert(0, G)
        returns_t = torch.tensor(returns, dtype=torch.float32, device=self.device)

        # Normalize returns for stability
        if len(returns_t) > 1:
            returns_t = (returns_t - returns_t.mean()) / (returns_t.std() + 1e-8)

        policy_loss = []
        for log_prob, G_t in zip(self.saved_log_probs, returns_t):
            policy_loss.append(-log_prob * G_t)

        self.optimizer.zero_grad()
        torch.stack(policy_loss).sum().backward()
        self.optimizer.step()

        self.saved_log_probs = []
        self.saved_rewards = []
        self.saved_states = []

    def episode_end(self) -> None:
        # REINFORCE updates at episode end via learn(done=True)
        pass

    def save(self, path: str) -> None:
        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "lr": self.lr,
                "gamma": self.gamma,
            },
            path,
        )

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint["policy_net"])