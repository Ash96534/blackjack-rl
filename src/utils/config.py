"""Central configuration for the Blackjack RL project."""

import os

# Project paths
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
MODELS_DIR = os.path.join(PROJECT_ROOT, "results", "models")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "results", "plots")

# Blackjack environment config
BLACKJACK_CONFIG = {
    "natural_pays": 1.5,      # Payout for natural blackjack (3:2)
    "dealer_hits_soft_17": False,  # Dealer stands on soft 17
    "num_decks": 1,           # Single deck (reshuffled each hand)
    "min_bet": 1,
    "max_bet": 10,
}

# Training config
TRAINING_CONFIG = {
    "num_episodes": 500_000,
    "eval_every": 50_000,
    "eval_episodes": 10_000,
    "seed": 42,
}

# Algorithm-specific hyperparameters
ALGO_CONFIGS = {
    "q_learning": {
        "lr": 0.1,
        "gamma": 1.0,
        "epsilon_start": 1.0,
        "epsilon_end": 0.01,
        "epsilon_decay": 0.99995,
    },
    "sarsa": {
        "lr": 0.1,
        "gamma": 1.0,
        "epsilon_start": 1.0,
        "epsilon_end": 0.01,
        "epsilon_decay": 0.99995,
    },
    "monte_carlo": {
        "gamma": 1.0,
        "epsilon_start": 1.0,
        "epsilon_end": 0.01,
        "epsilon_decay": 0.9995,
        "first_visit": True,
    },
    "dqn": {
        "lr": 1e-3,
        "gamma": 1.0,
        "epsilon_start": 1.0,
        "epsilon_end": 0.01,
        "epsilon_decay": 0.99995,
        "buffer_size": 100_000,
        "batch_size": 64,
        "target_update": 1_000,
        "hidden_dim": 128,
    },
    "reinforce": {
        "lr": 1e-3,
        "gamma": 1.0,
        "hidden_dim": 128,
    },
    "actor_critic": {
        "lr_actor": 1e-3,
        "lr_critic": 1e-3,
        "gamma": 1.0,
        "hidden_dim": 128,
    },
}

# Ensure directories exist
for _d in (RESULTS_DIR, MODELS_DIR, PLOTS_DIR):
    os.makedirs(_d, exist_ok=True)