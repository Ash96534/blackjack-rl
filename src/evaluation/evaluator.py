"""Evaluation and comparison utilities for Blackjack RL agents."""

from __future__ import annotations

import json
import os
from typing import Dict, List

import pandas as pd

from blackjack_env import BlackjackEnv
from training.trainer import evaluate
from utils.config import RESULTS_DIR


def compare_agents(
    agents: Dict[str, object],
    env: BlackjackEnv,
    num_episodes: int = 100_000,
) -> pd.DataFrame:
    """Evaluate multiple agents on the same env and return a comparison DataFrame."""
    rows = []
    for name, agent in agents.items():
        metrics = evaluate(agent, env, num_episodes)
        row = {"agent": name}
        row.update(metrics)
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values("mean_reward", ascending=False).reset_index(drop=True)
    return df


def save_comparison(df: pd.DataFrame, filename: str = "comparison.json") -> str:
    """Save comparison results to JSON and return the path."""
    path = os.path.join(RESULTS_DIR, filename)
    df.to_json(path, orient="records", indent=2)
    return path


def print_comparison(df: pd.DataFrame) -> None:
    """Pretty-print a comparison DataFrame."""
    print("\n" + "=" * 70)
    print("BLACKJACK RL AGENT COMPARISON")
    print("=" * 70)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=" * 70 + "\n")