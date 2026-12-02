"""Actor-Critic (A2C) agent for Blackjack."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from agents.base import BaseAgent


class ActorCriticNet(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
        )
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        features = self.shared(x)
        action_probs = torch.softmax(self.actor(features), dim=-1)
        state_value = self.critic(features)
        return action_probs, state_value


class ActorCriticAgent(BaseAgent):
    """Advantage Actor-Critic (A2C) with TD(0) advantage."""

    def __init__(
        self,
        action_space_n: int = 2,
        seed: int = 42,
        lr_actor: float = 1e-3,
        lr_critic: float = 1e-3,
        gamma: float = 1.0,
        hidden_dim: int = 128,
    ):
        super().__init__(action_space_n, seed)
        self.lr_actor = lr_actor
        self.lr_critic = lr_critic
        self.gamma = gamma

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.state_dim = 3

        self.net = ActorCriticNet(self.state_dim, action_space_n, hidden_dim).to(
            self.device
        )
        self.actor_optimizer = optim.Adam(self.net.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.net.critic.parameters(), lr=lr_critic)

        # Episode buffer
        self.saved_log_probs: list[torch.Tensor] = []
        self.saved_values: list[torch.Tensor] = []
        self.saved_rewards: list[float] = []

    def _state_to_tensor(self, state: Tuple[int, int, int]) -> torch.Tensor:
        return torch.tensor(state, dtype=torch.float32, device=self.device)

    def act(self, state: Tuple[int, int, int], eval_mode: bool = False) -> int:
        state_t = self._state_to_tensor(state).unsqueeze(0)
        probs, value = self.net(state_t)
        dist = torch.distributions.Categorical(probs)

        if eval_mode:
            action = probs.argmax(1).item()
        else:
            action = dist.sample().item()
            self.saved_log_probs.append(dist.log_prob(torch.tensor(action)))
            self.saved_values.append(value)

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
        if not done:
            return

        # Compute returns and advantages
        returns = []
        G = 0.0
        for r in reversed(self.saved_rewards):
            G = r + self.gamma * G
            returns.insert(0, G)
        returns_t = torch.tensor(returns, dtype=torch.float32, device=self.device)

        values_t = torch.stack(self.saved_values).squeeze(-1)
        advantages = returns_t - values_t.detach()

        # Normalize advantages
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Actor loss
        actor_losses = []
        for log_prob, adv in zip(self.saved_log_probs, advantages):
            actor_losses.append(-log_prob * adv)
        actor_loss = torch.stack(actor_losses).sum()

        # Critic loss (MSE between returns and value estimates)
        critic_loss = nn.MSELoss()(values_t.squeeze(-1), returns_t)

        # Single backward pass through shared network
        total_loss = actor_loss + critic_loss

        self.actor_optimizer.zero_grad()
        self.critic_optimizer.zero_grad()
        total_loss.backward()
        self.actor_optimizer.step()
        self.critic_optimizer.step()

        self.saved_log_probs = []
        self.saved_values = []
        self.saved_rewards = []

    def episode_end(self) -> None:
        pass

    def save(self, path: str) -> None:
        torch.save(
            {
                "net": self.net.state_dict(),
                "lr_actor": self.lr_actor,
                "lr_critic": self.lr_critic,
                "gamma": self.gamma,
            },
            path,
        )

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.net.load_state_dict(checkpoint["net"])