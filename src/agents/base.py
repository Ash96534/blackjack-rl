"""Base class for all Blackjack RL agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Tuple


class BaseAgent(ABC):
    """Interface every Blackjack agent must implement."""

    def __init__(self, action_space_n: int = 2, seed: int = 42):
        self.action_space_n = action_space_n
        self.seed = seed

    @abstractmethod
    def act(self, state: Tuple[int, int, int], eval_mode: bool = False) -> int:
        """Select an action for the given state."""
        ...

    @abstractmethod
    def learn(
        self,
        state: Tuple[int, int, int],
        action: int,
        reward: float,
        next_state: Tuple[int, int, int],
        done: bool,
    ) -> None:
        """Update the agent from a single (s, a, r, s', done) transition."""
        ...

    @abstractmethod
    def episode_end(self) -> None:
        """Called at the end of each episode (e.g. decay epsilon)."""
        ...

    @abstractmethod
    def save(self, path: str) -> None:
        """Persist the agent to disk."""
        ...

    @abstractmethod
    def load(self, path: str) -> None:
        """Load the agent from disk."""
        ...