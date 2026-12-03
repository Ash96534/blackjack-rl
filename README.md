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
| **PPO** *(planned)* | Deep, Policy Gradient | Proximal Policy Optimization with clipped objective |
| **Double DQN** *(planned)* | Deep, Off-policy | DQN with double Q-learning to reduce overestimation bias |
| **Basic Strategy** *(planned)* | Rule-based | Optimal Blackjack basic strategy as non-RL baseline |

## Training Results (500k episodes each, CPU)

Results saved to `results/` — models, comparison JSON, and plots are tracked in this repo.

| Agent | Win Rate | Draw Rate | Loss Rate | Mean Reward |
|-------|----------|-----------|-----------|-------------|
| **DQN** | 0.4304 | 0.0881 | 0.4815 | -0.0290 |
| **Q-Learning** | 0.4266 | 0.0885 | 0.4849 | -0.0360 |
| **Monte Carlo** | 0.4270 | 0.0785 | 0.4944 | -0.0455 |
| **SARSA** | 0.4233 | 0.0898 | 0.4869 | -0.0412 |
| **REINFORCE** | 0.4208 | 0.0710 | 0.5082 | -0.0659 |
| **Actor-Critic** | 0.4022 | 0.0868 | 0.5110 | -0.0868 |

### Agent Comparison

![Agent Comparison](results/plots/agent_comparison.png)

DQN edges out the tabular methods slightly on win rate and mean reward, but all algorithms converge near ~0.42 win rate against the dealer. Blackjack's house edge means even optimal play loses ~4-5% long-term, so a win rate above ~0.41 with draws ~0.08 indicates near-optimal play.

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

## Tooling

| Tool | Purpose |
|------|---------|
| **agent-browser** | Browser automation CLI (vercel-labs/agent-browser, Chrome 158) — use `agent-browser goto`, `agent-browser snapshot` for agentic web tasks |
| **Modal CLI** | Programmatic GPU training — `python -m modal token new` (one-time web auth), then `modal run` for T4 GPU training |

## Planned

- PPO agent (src/agents/ppo.py)
- Double DQN agent (src/agents/double_dqn.py)
- Basic Strategy baseline (src/agents/basic_strategy.py)

## License

MIT