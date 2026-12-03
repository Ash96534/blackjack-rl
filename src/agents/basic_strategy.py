"""Basic Strategy agent for Blackjack — rule-based, non-RL baseline.

Implements standard Blackjack basic strategy (H17 rules, no surrender/split/double
available since the action space is only HIT/STAND). Returns the optimal action
for every state; learn() is a no-op. Serves as a benchmark to measure RL agents
against.
"""

from __future__ import annotations

from typing import Tuple

from agents.base import BaseAgent

# Actions: 0 = STAND, 1 = HIT
STAND = 0
HIT = 1


class BasicStrategyAgent(BaseAgent):
    """Rule-based Blackjack basic strategy (no learning)."""

    def __init__(self, action_space_n: int = 2, seed: int = 42):
        super().__init__(action_space_n, seed)
        self.state_dim = 3

    def _basic_strategy_action(
        self, player_sum: int, dealer_showing: int, usable_ace: bool
    ) -> int:
        """Return STAND/HIT per standard basic strategy."""
        # Dealer card mapping: Ace = 11 (but in our env Ace shows as 1)
        dealer = dealer_showing

        if usable_ace:
            # Soft totals
            if player_sum <= 17:
                return HIT
            if player_sum == 18:
                # Stand vs 2-8, hit vs 9, 10, A
                if dealer in (9, 10, 11, 1):  # 9, 10, face, Ace
                    return HIT
                return STAND
            # Soft 19+
            return STAND
        else:
            # Hard totals
            if player_sum <= 8:
                return HIT
            if player_sum == 9:
                # Hit vs 2, 7-A; stand vs 3-6 (double not available)
                if dealer in (2, 7, 8, 9, 10, 11, 1):
                    return HIT
                return STAND
            if player_sum == 10:
                # Hit vs 10, A; stand vs 2-9 (double not available)
                if dealer in (10, 11, 1):
                    return HIT
                return STAND
            if player_sum == 11:
                # Hit vs A; stand vs 2-10 (double not available)
                if dealer in (11, 1):
                    return HIT
                return STAND
            if player_sum == 12:
                # Hit vs 2, 3, 7-A; stand vs 4-6
                if dealer in (2, 3, 7, 8, 9, 10, 11, 1):
                    return HIT
                return STAND
            if 13 <= player_sum <= 16:
                # Hit vs 7-A; stand vs 2-6
                if dealer in (7, 8, 9, 10, 11, 1):
                    return HIT
                return STAND
            # 17+
            return STAND

    def act(self, state: Tuple[int, int, int], eval_mode: bool = False) -> int:
        player_sum, dealer_showing, usable_ace = state
        return self._basic_strategy_action(player_sum, dealer_showing, usable_ace == 1)

    def learn(
        self,
        state: Tuple[int, int, int],
        action: int,
        reward: float,
        next_state: Tuple[int, int, int],
        done: bool,
    ) -> None:
        # No learning — fixed policy
        pass

    def episode_end(self) -> None:
        pass

    def save(self, path: str) -> None:
        import json
        import os

        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"agent": "basic_strategy", "type": "rule_based"}, f)

    def load(self, path: str) -> None:
        # Nothing to load — policy is fixed
        pass
