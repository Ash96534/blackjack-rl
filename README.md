# Blackjack Reinforcement Learning

A complete Blackjack RL project with multiple algorithms, training loops,
evaluation, and visual comparison.

## Algorithms Implemented

| Algorithm | Type | Description |
|-----------|------|-------------|
| **Q-Learning** | Tabular, Off-policy TD | Classic Q-learning with epsilon-greedy exploration |
| **SARSA** | Tabular, On-policy TD | State-Action-Reward-State-Action (on-policy) |
| **Monte Carlo** | Tabular, Model-free | First-visit MC with epsilon-greedy |
| **DQN** | Deep, Off-policy | Deep Q-Network with experience replay + target net |
| **REINFORCE** | Deep, Policy Gradient | Monte Carlo policy gradient |
| **Actor-Critic** | Deep, Actor-Critic | A2C with TD(0) advantage |

## Environment

Blackjack follows Sutton & Barto (Example 5.1):
- State: `(player_sum, dealer_showing_card, usable_ace)`
- Actions: `0 = STAND`, `1 = HIT`
- Reward: `+1` win, `-1` loss, `0` draw, `+1.5` natural blackjack
- Dealer hits until 17, stands on soft 17 (configurable)

## Project Structure

```
blackjack-rl/
├── src/
│   ├── blackjack_env.py      # Blackjack environment
│   ├── agents/
│   │   ├── base.py           # Base agent interface
│   │   ├── q_learning.py     # Q-Learning
│   │   ├── sarsa.py          # SARSA
│   │   ├── monte_carlo.py    # Monte Carlo
│   │   ├── dqn.py            # Deep Q-Network
│   │   ├── reinforce.py      # REINFORCE
│   │   └── actor_critic.py   # Actor-Critic (A2C)
│   ├── training/
│   │   └── trainer.py        # Training + evaluation loop
│   ├── evaluation/
│   │   └── evaluator.py      # Agent comparison
│   └── utils/
│       ├── config.py         # Hyperparameters
│       └── plots.py          # Visualization
├── experiments/
│   ├── train_agent.py        # Train a single agent
│   └── compare.py            # Train + compare all agents
├── results/                  # Models, plots, metrics
├── requirements.txt
└── README.md
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train a single agent
python experiments/train_agent.py q_learning

# Train and compare all agents
python experiments/compare.py
```

## Results

Training outputs go to `results/`:
- `results/models/*.pkl` — saved agents
- `results/plots/*.png` — training curves & comparison bars
- `results/*.json` — metrics history & final comparison

## License

MIT