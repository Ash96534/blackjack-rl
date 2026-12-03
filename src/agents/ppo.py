"""Proximal Policy Optimization (PPO) agent for Blackjack.

PPO with clipped surrogate objective, shared actor-critic network,
multiple epochs of minibatch updates per rollout, and GAE advantage estimation.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from agents.base import BaseAgent


class PPOActorCritic(nn.Module):
    """Shared network outputting action logits and state value."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.actor_head = nn.Linear(hidden_dim, action_dim)
        self.critic_head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        features = self.shared(x)
        action_logits = self.actor_head(features)
        state_value = self.critic_head(features).squeeze(-1)
        return action_logits, state_value

    def get_action_and_value(self, x, action=None):
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value


class PPOAgent(BaseAgent):
    """PPO agent: clipped surrogate objective with shared actor-critic."""

    def __init__(
        self,
        action_space_n: int = 2,
        seed: int = 42,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        ppo_epochs: int = 4,
        batch_size: int = 64,
        hidden_dim: int = 128,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
    ):
        super().__init__(action_space_n, seed)
        self.lr = lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.state_dim = 3
        self.rng = np.random.RandomState(seed)

        self.policy = PPOActorCritic(self.state_dim, action_space_n, hidden_dim).to(
            self.device
        )
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)

        # Rollout buffer (filled per-episode, cleared at learn time)
        self.states: list[Tuple[int, int, int]] = []
        self.actions: list[int] = []
        self.log_probs: list[torch.Tensor] = []
        self.rewards: list[float] = []
        self.dones: list[bool] = []
        self.values: list[float] = []

    def _state_to_tensor(self, state: Tuple[int, int, int]) -> torch.Tensor:
        return torch.tensor(state, dtype=torch.float32, device=self.device)

    def act(self, state: Tuple[int, int, int], eval_mode: bool = False) -> int:
        state_t = self._state_to_tensor(state).unsqueeze(0)
        with torch.no_grad():
            action, log_prob, entropy, value = self.policy.get_action_and_value(state_t)

        if eval_mode:
            return int(action.item())

        self.states.append(state)
        self.actions.append(int(action.item()))
        self.log_probs.append(log_prob)
        self.values.append(float(value.item()))

        return int(action.item())

    def learn(
        self,
        state: Tuple[int, int, int],
        action: int,
        reward: float,
        next_state: Tuple[int, int, int],
        done: bool,
    ) -> None:
        self.rewards.append(float(reward))
        self.dones.append(bool(done))

        if not done:
            return

        self._update()
        self._clear_buffer()

    def _update(self) -> None:
        n = len(self.rewards)
        if n == 0:
            return

        # Compute returns and advantages
        rewards = np.array(self.rewards, dtype=np.float32)
        dones = np.array(self.dones, dtype=np.bool_)
        values = np.array(self.values, dtype=np.float32)

        # Bootstrap: value of next state is 0 since episode ended
        next_value = 0.0

        # GAE advantage
        advantages = np.zeros(n, dtype=np.float32)
        returns = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae
            next_value = values[t]
        returns = advantages + values

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        states_t = torch.tensor(
            self.states, dtype=torch.float32, device=self.device
        )
        actions_t = torch.tensor(self.actions, dtype=torch.int64, device=self.device)
        old_log_probs_t = torch.stack(self.log_probs).detach().to(self.device)
        advantages_t = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        returns_t = torch.tensor(returns, dtype=torch.float32, device=self.device)

        # PPO epochs over minibatches
        indices = np.arange(n)
        for _ in range(self.ppo_epochs):
            self.rng.shuffle(indices)
            for start in range(0, n, self.batch_size):
                mb_idx = indices[start : start + self.batch_size]
                mb_states = states_t[mb_idx]
                mb_actions = actions_t[mb_idx]
                mb_old_log_probs = old_log_probs_t[mb_idx]
                mb_advantages = advantages_t[mb_idx]
                mb_returns = returns_t[mb_idx]

                _, new_log_probs, entropy, new_values = self.policy.get_action_and_value(
                    mb_states, mb_actions
                )

                ratio = torch.exp(new_log_probs - mb_old_log_probs)
                surr1 = ratio * mb_advantages
                surr2 = (
                    torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps)
                    * mb_advantages
                )
                actor_loss = -torch.min(surr1, surr2).mean()

                value_loss = ((new_values - mb_returns) ** 2).mean()

                loss = (
                    actor_loss
                    + self.value_coef * value_loss
                    - self.entropy_coef * entropy.mean()
                )

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

    def _clear_buffer(self) -> None:
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.values = []

    def episode_end(self) -> None:
        # PPO updates at episode end via learn(done=True)
        pass

    def save(self, path: str) -> None:
        torch.save(
            {
                "policy": self.policy.state_dict(),
                "lr": self.lr,
                "gamma": self.gamma,
                "gae_lambda": self.gae_lambda,
                "clip_eps": self.clip_eps,
                "ppo_epochs": self.ppo_epochs,
                "batch_size": self.batch_size,
                "entropy_coef": self.entropy_coef,
                "value_coef": self.value_coef,
            },
            path,
        )

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint["policy"])
