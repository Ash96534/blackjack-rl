"""Double DQN agent for Blackjack.

Like DQN with experience replay + target network, but uses Double Q-learning:
the online network selects the action, the target network evaluates its value,
reducing Q-value overestimation bias.
"""

from __future__ import annotations

import random
from collections import deque
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from agents.base import BaseAgent


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        return self.net(x)


class DoubleDQNAgent(BaseAgent):
    """Double DQN with experience replay and target network."""

    def __init__(
        self,
        action_space_n: int = 2,
        seed: int = 42,
        lr: float = 1e-3,
        gamma: float = 1.0,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.99995,
        buffer_size: int = 100_000,
        batch_size: int = 64,
        target_update: int = 1_000,
        hidden_dim: int = 128,
    ):
        super().__init__(action_space_n, seed)
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update
        self.rng = random.Random(seed)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.state_dim = 3  # (player_sum, dealer_showing, usable_ace)

        self.q_net = QNetwork(self.state_dim, action_space_n, hidden_dim).to(
            self.device
        )
        self.target_net = QNetwork(self.state_dim, action_space_n, hidden_dim).to(
            self.device
        )
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)

        self.replay_buffer = deque(maxlen=buffer_size)
        self.step_count = 0

    def _state_to_tensor(self, state: Tuple[int, int, int]) -> torch.Tensor:
        return torch.tensor(state, dtype=torch.float32, device=self.device)

    def act(self, state: Tuple[int, int, int], eval_mode: bool = False) -> int:
        eps = 0.0 if eval_mode else self.epsilon
        if self.rng.random() < eps:
            return self.rng.randrange(self.action_space_n)
        with torch.no_grad():
            state_t = self._state_to_tensor(state).unsqueeze(0)
            q_vals = self.q_net(state_t)
            return int(q_vals.argmax(1).item())

    def learn(
        self,
        state: Tuple[int, int, int],
        action: int,
        reward: float,
        next_state: Tuple[int, int, int],
        done: bool,
    ) -> None:
        self.replay_buffer.append((state, action, reward, next_state, done))
        self.step_count += 1

        if len(self.replay_buffer) < self.batch_size:
            return

        batch = self.rng.sample(self.replay_buffer, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states_t = torch.tensor(states, dtype=torch.float32, device=self.device)
        actions_t = torch.tensor(actions, dtype=torch.int64, device=self.device)
        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        next_states_t = torch.tensor(
            next_states, dtype=torch.float32, device=self.device
        )
        dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device)

        # Double Q-learning: online net selects action, target net evaluates
        current_q = (
            self.q_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)
        )
        with torch.no_grad():
            # Online network picks the best action
            next_actions = self.q_net(next_states_t).argmax(1)
            # Target network evaluates that action
            next_q = self.target_net(next_states_t).gather(
                1, next_actions.unsqueeze(1)
            ).squeeze(1)
            target_q = rewards_t + self.gamma * next_q * (1 - dones_t)

        loss = nn.MSELoss()(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.step_count % self.target_update == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

    def episode_end(self) -> None:
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save(self, path: str) -> None:
        torch.save(
            {
                "q_net": self.q_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "epsilon": self.epsilon,
            },
            path,
        )

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(checkpoint["q_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.epsilon = checkpoint["epsilon"]
