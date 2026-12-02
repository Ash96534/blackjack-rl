"""Visualization utilities for Blackjack RL training results."""

from __future__ import annotations

import json
import os
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from utils.config import RESULTS_DIR, PLOTS_DIR


def plot_training_curves(
    histories: dict[str, List[dict]],
    metric: str = "win_rate",
    filename: str = "training_curves.png",
) -> str:
    """Plot training curves for multiple agents."""
    plt.figure(figsize=(10, 6))

    for agent_name, history in histories.items():
        if not history:
            continue
        df = pd.DataFrame(history)
        plt.plot(df["episode"], df[metric], label=agent_name, marker="o", markersize=3)

    plt.xlabel("Episode")
    plt.ylabel(metric.replace("_", " ").title())
    plt.title(f"Blackjack RL — {metric.replace('_', ' ').title()} over Training")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    path = os.path.join(PLOTS_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_comparison_bar(
    comparison_df: pd.DataFrame,
    metric: str = "mean_reward",
    filename: str = "agent_comparison.png",
) -> str:
    """Bar chart comparing agents on a single metric."""
    plt.figure(figsize=(10, 6))
    df = comparison_df.sort_values(metric, ascending=True)
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(df)))
    plt.barh(df["agent"], df[metric], color=colors)
    plt.xlabel(metric.replace("_", " ").title())
    plt.title(f"Agent Comparison — {metric.replace('_', ' ').title()}")
    plt.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()

    path = os.path.join(PLOTS_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    return path


# numpy import needed for linspace
import numpy as np  # noqa: E402


def save_history(history: List[dict], agent_name: str, filename: str | None = None) -> str:
    """Save a single agent's training history to JSON."""
    if filename is None:
        filename = f"{agent_name}_history.json"
    path = os.path.join(RESULTS_DIR, filename)
    with open(path, "w") as f:
        json.dump(history, f, indent=2)
    return path