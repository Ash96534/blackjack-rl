"""Training loop for Blackjack RL agents."""

from __future__ import annotations

import os
import pickle
import time
from typing import Callable, Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from blackjack_env import BlackjackEnv
from agents.base import BaseAgent
from utils.config import RESULTS_DIR, MODELS_DIR, TRAINING_CONFIG


def evaluate(
    agent: BaseAgent,
    env: BlackjackEnv,
    num_episodes: int,
) -> Dict[str, float]:
    """Run evaluation episodes and return win/draw/loss rates + mean reward."""
    wins = draws = losses = 0
    total_reward = 0.0

    for _ in range(num_episodes):
        state = env.reset()
        done = False
        episode_reward = 0.0
        while not done:
            action = agent.act(state, eval_mode=True)
            state, reward, done, _ = env.step(action)
            episode_reward += reward

        total_reward += episode_reward
        if episode_reward > 0:
            wins += 1
        elif episode_reward < 0:
            losses += 1
        else:
            draws += 1

    n = num_episodes
    return {
        "win_rate": wins / n,
        "draw_rate": draws / n,
        "loss_rate": losses / n,
        "mean_reward": total_reward / n,
    }


def train(
    agent: BaseAgent,
    env: BlackjackEnv,
    num_episodes: int = TRAINING_CONFIG["num_episodes"],
    eval_every: int = TRAINING_CONFIG["eval_every"],
    eval_episodes: int = TRAINING_CONFIG["eval_episodes"],
    seed: int = TRAINING_CONFIG["seed"],
    save_path: str | None = None,
    progress_callback: Callable[[int, Dict[str, float]], None] | None = None,
) -> List[Dict[str, float]]:
    """Train an agent and return a list of evaluation snapshots."""
    eval_history: List[Dict[str, float]] = []
    start_time = time.time()

    for episode in tqdm(range(num_episodes), desc=f"Training {agent.__class__.__name__}"):
        state = env.reset(seed=seed + episode if seed is not None else None)
        done = False
        while not done:
            action = agent.act(state, eval_mode=False)
            next_state, reward, done, _ = env.step(action)
            agent.learn(state, action, reward, next_state, done)
            state = next_state
        agent.episode_end()

        if (episode + 1) % eval_every == 0:
            metrics = evaluate(agent, env, eval_episodes)
            metrics["episode"] = episode + 1
            metrics["elapsed_min"] = (time.time() - start_time) / 60.0
            eval_history.append(metrics)

            if progress_callback:
                progress_callback(episode + 1, metrics)

            print(
                f"  [ep {episode + 1}] win={metrics['win_rate']:.3f} "
                f"draw={metrics['draw_rate']:.3f} loss={metrics['loss_rate']:.3f} "
                f"mean_r={metrics['mean_reward']:.3f}"
            )

    # Final save
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        agent.save(save_path)

    return eval_history