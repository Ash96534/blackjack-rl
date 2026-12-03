"""Audit: load all 9 trained models, re-evaluate, regenerate JSON + plots."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import pandas as pd

from blackjack_env import BlackjackEnv
from agents import AGENT_REGISTRY
from training.trainer import evaluate
from evaluation.evaluator import save_comparison, print_comparison
from utils.plots import plot_comparison_bar
from utils.config import (
    MODELS_DIR,
    PLOTS_DIR,
    RESULTS_DIR,
    TRAINING_CONFIG,
    BLACKJACK_CONFIG,
)

EVAL_EPISODES = 100_000

def load_agent(algo_name: str, agent_cls, model_path: str):
    """Instantiate agent and load saved model if available."""
    agent = agent_cls(seed=TRAINING_CONFIG["seed"])
    if not os.path.exists(model_path):
        print(f"  [WARNING] No model found at {model_path}, using untrained agent")
        return agent
    try:
        agent.load(model_path)
        print(f"  [OK] Loaded {algo_name} from {os.path.basename(model_path)}")
    except Exception as e:
        print(f"  [WARN] Failed to load {algo_name}: {e}")
    return agent


def main():
    env = BlackjackEnv(**BLACKJACK_CONFIG)
    rows = []

    for algo_name, agent_cls in AGENT_REGISTRY.items():
        model_path = os.path.join(MODELS_DIR, f"{algo_name}_compare.pkl")
        print(f"\n=== Evaluating {algo_name} ({EVAL_EPISODES:,} episodes) ===")
        agent = load_agent(algo_name, agent_cls, model_path)
        metrics = evaluate(agent, env, EVAL_EPISODES)
        row = {"agent": algo_name}
        row.update(metrics)
        rows.append(row)
        print(f"  win={metrics['win_rate']:.4f} draw={metrics['draw_rate']:.4f} "
              f"loss={metrics['loss_rate']:.4f} mean_r={metrics['mean_reward']:.4f}")

    df = pd.DataFrame(rows)
    df = df.sort_values("mean_reward", ascending=False).reset_index(drop=True)

    print_comparison(df)

    json_path = save_comparison(df, filename="final_comparison.json")
    bar_win = plot_comparison_bar(df, metric="win_rate")
    bar_reward = plot_comparison_bar(df, metric="mean_reward")

    print(f"\nSaved JSON: {json_path}")
    print(f"Saved plots: {bar_win}, {bar_reward}")
    return df


if __name__ == "__main__":
    main()
