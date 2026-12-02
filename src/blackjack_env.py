"""Blackjack environment implementing the classic Sutton & Barto formulation.

State: (player_sum, dealer_showing_card, usable_ace)
  - player_sum: player's current hand total (4..21)
  - dealer_showing_card: dealer's face-up card (1..10, where 1 = Ace)
  - usable_ace: whether player has a usable ace (0 or 1)

Actions: 0 = STAND, 1 = HIT

Rewards: +1 win, -1 loss, 0 draw/tie, +1.5 natural blackjack win.
"""

from __future__ import annotations

import random
from typing import Tuple

import numpy as np


ACTION_STAND = 0
ACTION_HIT = 1
ACTION_NAMES = {ACTION_STAND: "STAND", ACTION_HIT: "HIT"}


class Card:
    __slots__ = ("rank", "value")

    def __init__(self, rank: int):
        # rank: 1=Ace, 2..10, 11=Jack, 12=Queen, 13=King
        self.rank = rank
        self.value = 10 if rank >= 10 else rank


class Deck:
    def __init__(self, num_decks: int = 1, seed: int | None = None):
        self.num_decks = num_decks
        self.rng = random.Random(seed)
        self.cards: list[Card] = []
        self.reset()

    def reset(self):
        self.cards = [Card(r) for _ in range(self.num_decks) for r in range(1, 14)]
        self.rng.shuffle(self.cards)

    def draw(self) -> Card:
        if len(self.cards) < 10:  # reshuffle when running low
            self.reset()
        return self.cards.pop()


def hand_value(cards: list[Card]) -> Tuple[int, bool]:
    """Return (total, usable_ace) for a list of cards."""
    total = sum(c.value for c in cards)
    num_aces = sum(1 for c in cards if c.rank == 1)
    usable_ace = False
    while num_aces > 0 and total + 10 <= 21:
        total += 10
        usable_ace = True
        num_aces -= 1
    return total, usable_ace


class BlackjackEnv:
    """Simple Blackjack environment.

    The player plays against a dealer.  The player acts first (hit/stand).
    If the player busts, the hand ends immediately with a loss.  Otherwise
    the dealer draws until reaching 17 or higher.
    """

    def __init__(
        self,
        natural_pays: float = 1.5,
        dealer_hits_soft_17: bool = False,
        num_decks: int = 1,
        seed: int | None = None,
    ):
        self.natural_pays = natural_pays
        self.dealer_hits_soft_17 = dealer_hits_soft_17
        self.num_decks = num_decks
        self.deck = Deck(num_decks, seed=seed)
        self.rng = random.Random(seed)

        # Episode state
        self.player_cards: list[Card] = []
        self.dealer_cards: list[Card] = []
        self.done = False
        self.natural = False

    def reset(self, seed: int | None = None) -> Tuple[int, int, int]:
        if seed is not None:
            self.rng = random.Random(seed)
            self.deck = Deck(self.num_decks, seed=seed)
        self.player_cards = []
        self.dealer_cards = []
        self.done = False
        self.natural = False

        # Initial deal: two cards each
        self.player_cards.append(self.deck.draw())
        self.dealer_cards.append(self.deck.draw())
        self.player_cards.append(self.deck.draw())
        self.dealer_cards.append(self.deck.draw())

        player_sum, usable_ace = hand_value(self.player_cards)
        dealer_showing = self.dealer_cards[0].value
        if dealer_showing == 1:
            dealer_showing = 1  # Ace shows as 1

        # Check for natural blackjack
        if player_sum == 21 and len(self.player_cards) == 2:
            self.natural = True

        return (player_sum, dealer_showing, int(usable_ace))

    def step(self, action: int) -> Tuple[Tuple[int, int, int], float, bool, dict]:
        if self.done:
            raise RuntimeError("Episode is done. Call reset().")

        info = {"natural": self.natural}

        if action == ACTION_HIT:
            self.player_cards.append(self.deck.draw())
            player_sum, usable_ace = hand_value(self.player_cards)
            dealer_showing = self.dealer_cards[0].value
            if dealer_showing == 1:
                dealer_showing = 1

            if player_sum > 21:
                self.done = True
                return (player_sum, dealer_showing, int(usable_ace)), -1.0, True, info
            return (player_sum, dealer_showing, int(usable_ace)), 0.0, False, info

        elif action == ACTION_STAND:
            # Dealer plays
            dealer_sum, dealer_usable = hand_value(self.dealer_cards)

            while dealer_sum < 17 or (
                self.dealer_hits_soft_17 and dealer_sum == 17 and dealer_usable
            ):
                self.dealer_cards.append(self.deck.draw())
                dealer_sum, dealer_usable = hand_value(self.dealer_cards)

            player_sum, player_usable = hand_value(self.player_cards)
            dealer_showing = self.dealer_cards[0].value
            if dealer_showing == 1:
                dealer_showing = 1

            self.done = True

            if dealer_sum > 21:
                reward = self.natural_pays if self.natural else 1.0
                return (player_sum, dealer_showing, int(player_usable)), reward, True, info
            elif player_sum > dealer_sum:
                reward = self.natural_pays if self.natural else 1.0
                return (player_sum, dealer_showing, int(player_usable)), reward, True, info
            elif player_sum < dealer_sum:
                return (player_sum, dealer_showing, int(player_usable)), -1.0, True, info
            else:
                return (player_sum, dealer_showing, int(player_usable)), 0.0, True, info

        else:
            raise ValueError(f"Invalid action: {action}")

    def action_space_n(self) -> int:
        return 2

    def observation_space(self) -> Tuple[int, int, int]:
        # (player_sum 4..21, dealer_showing 1..10, usable_ace 0/1)
        return (21, 10, 2)