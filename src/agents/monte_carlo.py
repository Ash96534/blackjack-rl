"""First-visit Monte Carlo agent for Blackjack."""

from __future__ import annotations

from collections import defaultdict
from typing import Tuple

import numpy as np

from agents.base import BaseAgent


class MonteCarloAgent(BaseAgent):
    """First-visit Monte Carlo with epsilon-greedy exploration."""

    def __init__(
        self,
        action_space_n: int = 2,
        seed: int = 42,
        gamma: float = 1.0,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.9995,
        first_visit: bool = True,
    ):
        super().__init__(action_space_n, seed)
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.first_visit = first_visit
        self.rng = np.random.RandomState(seed)

        self.q_table: dict[Tuple[int, int, int], np.ndarray] = defaultdict(
            lambda: np.zeros(action_space_n, dtype=np.float32)
        )
        self.returns: dict[Tuple[Tuple[int, int, int], int], list[float]] = (
            defaultdict(list)
        )

        # Episode buffer
        self.episode: list[tuple] = []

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
        self.episode.append((state, action, reward))
        if not done:
            return

        # Process the full episode
        G = 0.0
        visited: set = set()
        for t in reversed(range(len(self.episode))):
            s_t, a_t, r_t = self.episode[t]
            G = self.gamma * G + r_t
            sa_pair = (s_t, a_t)
            if self.first_visit and sa_pair in visited:
                continue
            visited.add(sa_pair)
            self.returns[sa_pair].append(G)
            self.q_table[s_t][a_t] = float(np.mean(self.returns[sa_pair]))

        self.episode = []

    def episode_end(self) -> None:
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save(self, path: str) -> None:
        import pickle

        data = {
            "q_table": dict(self.q_table),
            "epsilon": self.epsilon,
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