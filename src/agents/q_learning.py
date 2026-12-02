"""Tabular Q-Learning agent for Blackjack."""

from __future__ import annotations

from collections import defaultdict
from typing import Tuple

import numpy as np

from agents.base import BaseAgent


class QLearningAgent(BaseAgent):
    """Tabular Q-Learning with epsilon-greedy exploration."""

    def __init__(
        self,
        action_space_n: int = 2,
        seed: int = 42,
        lr: float = 0.1,
        gamma: float = 1.0,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.99995,
    ):
        super().__init__(action_space_n, seed)
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.RandomState(seed)
        self.q_table: dict[Tuple[int, int, int], np.ndarray] = defaultdict(
            lambda: np.zeros(action_space_n, dtype=np.float32)
        )

    def act(self, state: Tuple[int, int, int], eval_mode: bool = False) -> int:
        eps = 0.0 if eval_mode else self.epsilon
        if self.rng.rand() < eps:
            return int(self.rng.randint(self.action_space_n))
        q_vals = self.q_table[state]
        return int(np.argmax(q_vals))

    def learn(
        self,
        state: Tuple[int, int, int],
        action: int,
        reward: float,
        next_state: Tuple[int, int, int],
        done: bool,
    ) -> None:
        q_current = self.q_table[state][action]
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[next_state])
        self.q_table[state][action] = q_current + self.lr * (target - q_current)

    def episode_end(self) -> None:
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save(self, path: str) -> None:
        import pickle

        data = {
            "q_table": dict(self.q_table),
            "epsilon": self.epsilon,
            "lr": self.lr,
            "gamma": self.gamma,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)

    def load(self, path: str) -> None:
        import pickle

        with open(path, "rb") as f:
            data = pickle.load(f)
        self.q_table = defaultdict(
            lambda: np.zeros(self.action_space_n, dtype=np.float32), data["q_table"]
        )
        self.epsilon = data["epsilon"]