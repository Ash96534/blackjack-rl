from agents.q_learning import QLearningAgent
from agents.sarsa import SARSAAgent
from agents.monte_carlo import MonteCarloAgent
from agents.dqn import DQNAgent
from agents.double_dqn import DoubleDQNAgent
from agents.reinforce import REINFORCEAgent
from agents.actor_critic import ActorCriticAgent
from agents.ppo import PPOAgent
from agents.basic_strategy import BasicStrategyAgent

AGENT_REGISTRY = {
    "q_learning": QLearningAgent,
    "sarsa": SARSAAgent,
    "monte_carlo": MonteCarloAgent,
    "dqn": DQNAgent,
    "double_dqn": DoubleDQNAgent,
    "reinforce": REINFORCEAgent,
    "actor_critic": ActorCriticAgent,
    "ppo": PPOAgent,
    "basic_strategy": BasicStrategyAgent,
}