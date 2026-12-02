"""Compare all Blackjack RL agents side by side."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from blackjack_env import BlackjackEnv
from agents import AGENT_REGISTRY
from training.trainer import train, evaluate
from evaluation.evaluator import compare_agents, save_comparison, print_comparison
from utils.plots import plot_comparison_bar
from utils.config import (
    MODELS_DIR,
    PLOTS_DIR,
    ALGO_CONFIGS,
    TRAINING_CONFIG,
    BLACKJACK_CONFIG,
)


def main(num_episodes: int | None = None, eval_episodes: int = 100_000):
    env = BlackjackEnv(**BLACKJACK_CONFIG)
    num_episodes = num_episodes or TRAINING_CONFIG["num_episodes"]

    agents = {}
    histories = {}

    print(f"Training {len(AGENT_REGISTRY)} agents for {num_episodes:,} episodes each...\n")

    for algo_name, agent_cls in AGENT_REGISTRY.items():
        algo_cfg = ALGO_CONFIGS.get(algo_name, {})
        agent = agent_cls(seed=TRAINING_CONFIG["seed"], **algo_cfg)

        save_path = os.path.join(MODELS_DIR, f"{algo_name}_compare.pkl")
        history = train(
            agent,
            env,
            num_episodes=num_episodes,
            eval_every=TRAINING_CONFIG["eval_every"],
            eval_episodes=TRAINING_CONFIG["eval_episodes"],
            seed=TRAINING_CONFIG["seed"],
            save_path=save_path,
        )
        agents[algo_name] = agent
        histories[algo_name] = history

    # Final comparison
    print("\nRunning final comparison...")
    comparison = compare_agents(agents, env, num_episodes=eval_episodes)
    print_comparison(comparison)

    # Save results
    json_path = save_comparison(comparison, filename="final_comparison.json")
    bar_path = plot_comparison_bar(comparison, metric="mean_reward")
    bar_path2 = plot_comparison_bar(comparison, metric="win_rate")

    print(f"Comparison JSON saved to: {json_path}")
    print(f"Bar charts saved to: {bar_path}, {bar_path2}")

    return comparison, agents, histories


if __name__ == "__main__":
    main()