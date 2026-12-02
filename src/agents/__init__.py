from agents.q_learning import QLearningAgent
from agents.sarsa import SARSAAgent
from agents.monte_carlo import MonteCarloAgent
from agents.dqn import DQNAgent
from agents.reinforce import REINFORCEAgent
from agents.actor_critic import ActorCriticAgent

AGENT_REGISTRY = {
    "q_learning": QLearningAgent,
    "sarsa": SARSAAgent,
    "monte_carlo": MonteCarloAgent,
    "dqn": DQNAgent,
    "reinforce": REINFORCEAgent,
    "actor_critic": ActorCriticAgent,
}