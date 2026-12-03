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
| **PPO** | Deep, Policy Gradient | Proximal Policy Optimization with clipped objective |
| **Double DQN** | Deep, Off-policy | DQN with double Q-learning to reduce overestimation bias |
| **Basic Strategy** | Rule-based | Optimal Blackjack basic strategy as non-RL baseline |

## Training Results

Results saved to `results/` — models, comparison JSON, and plots are tracked in this repo.

| Agent | Episodes | Win Rate | Draw Rate | Loss Rate | Mean Reward |
|-------|----------|----------|-----------|-----------|-------------|
| **Double DQN** | 500k | 0.4331 | 0.0786 | 0.4883 | -0.0330 |
| **DQN** | 500k | 0.4318 | 0.0863 | 0.4819 | -0.0279 |
| **Q-Learning** | 500k | 0.4257 | 0.0886 | 0.4858 | -0.0384 |
| **SARSA** | 500k | 0.4227 | 0.0909 | 0.4865 | -0.0423 |
| **Monte Carlo** | 500k | 0.4246 | 0.0784 | 0.4970 | -0.0502 |
| **Basic Strategy** | 500k | 0.4087 | 0.0787 | 0.5126 | -0.0818 |
| **REINFORCE** | 500k | 0.4021 | 0.0591 | 0.5388 | -0.1155 |
| **Actor-Critic** | 500k | 0.3815 | 0.0454 | 0.5731 | -0.1694 |
| **PPO** | 10k | 0.2017 | 0.0308 | 0.7675 | -0.5497 |

### Agent Comparison

![Agent Comparison](results/plots/agent_comparison.png)

Double DQN edges out all other methods on win rate (0.4334). All tabular methods and DQN converge near ~0.42-0.43 win rate. PPO with only 10k episodes is under-trained — it needs more episodes to converge. Blackjack's house edge means even optimal play loses ~4-5% long-term, so a win rate above ~0.41 with draws ~0.08 indicates near-optimal play.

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
│   │   ├── double_dqn.py     # Double DQN
│   │   ├── reinforce.py      # REINFORCE
│   │   ├── actor_critic.py   # Actor-Critic (A2C)
│   │   ├── ppo.py            # Proximal Policy Optimization
│   │   └── basic_strategy.py # Basic Strategy baseline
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

## Tooling

| Tool | Purpose |
|------|---------|
| **agent-browser** | Browser automation CLI (vercel-labs/agent-browser, Chrome 158) — use `agent-browser goto`, `agent-browser snapshot` for agentic web tasks |
| **Modal CLI** | Programmatic GPU training — `python -m modal token new` (one-time web auth), then `modal run` for T4 GPU training |

## Planned

- PPO with more episodes (currently trained on 10k — needs 100k+ for convergence)
- Hyperparameter sweep for all agents
- Card counting (Hi-Lo) agent variant
- Dockerfile for reproducible training
- GitHub Actions CI that trains on push

## License

MIT