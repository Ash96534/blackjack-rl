"""Individual training scripts for each algorithm."""

from __future__ import annotations

import os
import sys

# Allow running as a script from the experiments/ directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from blackjack_env import BlackjackEnv
from agents import AGENT_REGISTRY
from training.trainer import train
from utils.config import (
    MODELS_DIR,
    ALGO_CONFIGS,
    TRAINING_CONFIG,
    BLACKJACK_CONFIG,
)


def train_agent(algo_name: str, num_episodes: int | None = None):
    """Train a single agent and save results."""
    if algo_name not in AGENT_REGISTRY:
        raise ValueError(f"Unknown algorithm: {algo_name}. Options: {list(AGENT_REGISTRY)}")

    env = BlackjackEnv(**BLACKJACK_CONFIG)
    agent_cls = AGENT_REGISTRY[algo_name]
    algo_cfg = ALGO_CONFIGS.get(algo_name, {})
    agent = agent_cls(seed=TRAINING_CONFIG["seed"], **algo_cfg)

    save_path = os.path.join(MODELS_DIR, f"{algo_name}.pkl")
    num_episodes = num_episodes or TRAINING_CONFIG["num_episodes"]

    print(f"Training {algo_name} for {num_episodes:,} episodes...")
    history = train(
        agent,
        env,
        num_episodes=num_episodes,
        eval_every=TRAINING_CONFIG["eval_every"],
        eval_episodes=TRAINING_CONFIG["eval_episodes"],
        seed=TRAINING_CONFIG["seed"],
        save_path=save_path,
    )
    print(f"Model saved to {save_path}")
    return agent, history


if __name__ == "__main__":
    algo = sys.argv[1] if len(sys.argv) > 1 else "q_learning"
    train_agent(algo)