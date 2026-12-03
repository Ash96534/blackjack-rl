"""Modal script for training PPO on Blackjack RL via T4 GPU.

Run with: python3 -m modal run modal_training.py
"""

import os
import sys

from modal import App, Image

app = App("blackjack-rl-ppo")

# Image with PyTorch and dependencies
image = (
    Image.debian_slim()
    .pip_install(
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "tqdm>=4.65.0",
    )
)


@app.function(
    image=image,
    gpu="T4",
    timeout=3600,
)
def train_ppo(
    num_episodes: int = 100_000,
    eval_episodes: int = 10_000,
    seed: int = 42,
    lr: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    ppo_epochs: int = 4,
    batch_size: int = 64,
    hidden_dim: int = 128,
    entropy_coef: float = 0.01,
    value_coef: float = 0.5,
):
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.distributions import Categorical
    import numpy as np
    from tqdm import tqdm

    # Inline Blackjack environment
    class BlackjackEnv:
        def __init__(self, natural_pays=1.5, dealer_hits_soft_17=False, num_decks=1):
            self.natural_pays = natural_pays
            self.dealer_hits_soft_17 = dealer_hits_soft_17
            self.num_decks = num_decks
            self.rng = np.random.RandomState(42)

        def reset(self, seed=None):
            if seed is not None:
                self.rng = np.random.RandomState(seed)
            self.deck = list(range(1, 11)) * 4 * self.num_decks
            self.rng.shuffle(self.deck)
            self.player_cards = [self._draw(), self._draw()]
            self.dealer_cards = [self._draw(), self._draw()]
            self.done = False
            return self._get_state()

        def _draw(self):
            if len(self.deck) < 10:
                self.deck = list(range(1, 11)) * 4 * self.num_decks
                self.rng.shuffle(self.deck)
            return self.deck.pop()

        def _hand_value(self, cards):
            total = sum(cards)
            aces = cards.count(1)
            usable_ace = False
            while aces > 0 and total + 10 <= 21:
                total += 10
                usable_ace = True
                aces -= 1
            return total, usable_ace

        def _get_state(self):
            player_sum, usable_ace = self._hand_value(self.player_cards)
            dealer_showing = self.dealer_cards[0] if self.dealer_cards[0] != 1 else 1
            return (player_sum, dealer_showing, 1 if usable_ace else 0)

        def step(self, action):
            if action == 1:  # HIT
                self.player_cards.append(self._draw())
                player_sum, _ = self._hand_value(self.player_cards)
                if player_sum > 21:
                    self.done = True
                    return self._get_state(), -1.0, True, {}
                return self._get_state(), 0.0, False, {}
            else:  # STAND
                self.done = True
                player_sum, _ = self._hand_value(self.player_cards)
                dealer_sum, _ = self._hand_value(self.dealer_cards)
                while dealer_sum < 17 or (self.dealer_hits_soft_17 and dealer_sum == 17):
                    self.dealer_cards.append(self._draw())
                    dealer_sum, _ = self._hand_value(self.dealer_cards)
                if dealer_sum > 21:
                    return self._get_state(), 1.0, True, {}
                if player_sum > dealer_sum:
                    return self._get_state(), 1.0, True, {}
                elif player_sum < dealer_sum:
                    return self._get_state(), -1.0, True, {}
                else:
                    return self._get_state(), 0.0, True, {}

    # Inline PPO Agent
    class PPOActorCritic(nn.Module):
        def __init__(self, state_dim, action_dim, hidden_dim=128):
            super().__init__()
            self.shared = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
            self.actor_head = nn.Linear(hidden_dim, action_dim)
            self.critic_head = nn.Linear(hidden_dim, 1)

        def forward(self, x):
            features = self.shared(x)
            return self.actor_head(features), self.critic_head(features).squeeze(-1)

        def get_action_and_value(self, x, action=None):
            logits, value = self.forward(x)
            dist = Categorical(logits=logits)
            if action is None:
                action = dist.sample()
            return action, dist.log_prob(action), dist.entropy(), value

    class PPOAgent:
        def __init__(self, action_space_n=2, seed=42, lr=3e-4, gamma=0.99,
                     gae_lambda=0.95, clip_eps=0.2, ppo_epochs=4,
                     batch_size=64, hidden_dim=128, entropy_coef=0.01,
                     value_coef=0.5):
            self.action_space_n = action_space_n
            self.seed = seed
            self.lr = lr
            self.gamma = gamma
            self.gae_lambda = gae_lambda
            self.clip_eps = clip_eps
            self.ppo_epochs = ppo_epochs
            self.batch_size = batch_size
            self.entropy_coef = entropy_coef
            self.value_coef = value_coef
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.state_dim = 3
            self.rng = np.random.RandomState(seed)
            self.policy = PPOActorCritic(self.state_dim, action_space_n, hidden_dim).to(self.device)
            self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
            self.states = []
            self.actions = []
            self.log_probs = []
            self.rewards = []
            self.dones = []
            self.values = []

        def act(self, state, eval_mode=False):
            state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                action, log_prob, _, value = self.policy.get_action_and_value(state_t)
            if not eval_mode:
                self.states.append(tuple(state))
                self.actions.append(int(action.item()))
                self.log_probs.append(log_prob)
                self.values.append(float(value.item()))
            return int(action.item())

        def learn(self, state, action, reward, next_state, done):
            self.rewards.append(float(reward))
            self.dones.append(bool(done))
            if not done:
                return
            self._update()
            self._clear_buffer()

        def _update(self):
            n = len(self.rewards)
            if n == 0:
                return
            rewards = np.array(self.rewards, dtype=np.float32)
            dones = np.array(self.dones, dtype=np.bool_)
            values = np.array(self.values, dtype=np.float32)
            advantages = np.zeros(n, dtype=np.float32)
            returns = np.zeros(n, dtype=np.float32)
            gae = 0.0
            for t in reversed(range(n)):
                delta = rewards[t] + self.gamma * 0.0 * (1 - dones[t]) - values[t]
                gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
                advantages[t] = gae
            returns = advantages + values
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            states_t = torch.tensor(self.states, dtype=torch.float32, device=self.device)
            actions_t = torch.tensor(self.actions, dtype=torch.int64, device=self.device)
            old_log_probs_t = torch.stack(self.log_probs).detach().to(self.device)
            advantages_t = torch.tensor(advantages, dtype=torch.float32, device=self.device)
            returns_t = torch.tensor(returns, dtype=torch.float32, device=self.device)
            indices = np.arange(n)
            for _ in range(self.ppo_epochs):
                self.rng.shuffle(indices)
                for start in range(0, n, self.batch_size):
                    mb_idx = indices[start:start + self.batch_size]
                    mb_states = states_t[mb_idx]
                    mb_actions = actions_t[mb_idx]
                    mb_old_log_probs = old_log_probs_t[mb_idx]
                    mb_advantages = advantages_t[mb_idx]
                    mb_returns = returns_t[mb_idx]
                    _, new_log_probs, entropy, new_values = self.policy.get_action_and_value(mb_states, mb_actions)
                    ratio = torch.exp(new_log_probs - mb_old_log_probs)
                    surr1 = ratio * mb_advantages
                    surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * mb_advantages
                    actor_loss = -torch.min(surr1, surr2).mean()
                    value_loss = ((new_values - mb_returns) ** 2).mean()
                    loss = actor_loss + self.value_coef * value_loss - self.entropy_coef * entropy.mean()
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

        def _clear_buffer(self):
            self.states = []
            self.actions = []
            self.log_probs = []
            self.rewards = []
            self.dones = []
            self.values = []

        def episode_end(self):
            pass

        def save(self, path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save({"policy": self.policy.state_dict()}, path)

    # Training loop
    env = BlackjackEnv(natural_pays=1.5, dealer_hits_soft_17=False, num_decks=1)
    agent = PPOAgent(
        action_space_n=2, seed=seed, lr=lr, gamma=gamma,
        gae_lambda=gae_lambda, clip_eps=clip_eps, ppo_epochs=ppo_epochs,
        batch_size=batch_size, hidden_dim=hidden_dim,
        entropy_coef=entropy_coef, value_coef=value_coef,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training PPO on device: {device}")

    eval_history = []

    for episode in tqdm(range(num_episodes), desc="Training PPOAgent"):
        state = env.reset(seed=seed + episode if seed is not None else None)
        done = False
        while not done:
            action = agent.act(state, eval_mode=False)
            next_state, reward, done, _ = env.step(action)
            agent.learn(state, action, reward, next_state, done)
            state = next_state
        agent.episode_end()

        if (episode + 1) % max(5000, num_episodes // 20) == 0:
            wins = draws = losses = 0
            total_reward = 0.0
            for _ in range(eval_episodes):
                s = env.reset()
                d = False
                ep_r = 0.0
                while not d:
                    a = agent.act(s, eval_mode=True)
                    s, r, d, _ = env.step(a)
                    ep_r += r
                total_reward += ep_r
                if ep_r > 0: wins += 1
                elif ep_r < 0: losses += 1
                else: draws += 1
            n = eval_episodes
            metrics = {
                "win_rate": wins / n,
                "draw_rate": draws / n,
                "loss_rate": losses / n,
                "mean_reward": total_reward / n,
                "episode": episode + 1,
            }
            eval_history.append(metrics)
            print(f"  [ep {episode + 1}] win={metrics['win_rate']:.3f} "
                  f"draw={metrics['draw_rate']:.3f} loss={metrics['loss_rate']:.3f} "
                  f"mean_r={metrics['mean_reward']:.3f}")

    # Save model
    os.makedirs("/root/blackjack-rl/results/models", exist_ok=True)
    agent.save("/root/blackjack-rl/results/models/ppo_compare.pkl")

    final = eval_history[-1] if eval_history else {}
    print(f"PPO training complete! Final eval: {final}")
    return final


@app.local_entrypoint()
def main(
    num_episodes: int = 100_000,
    eval_episodes: int = 10_000,
    seed: int = 42,
):
    print(f"Starting PPO training on Modal T4 GPU ({num_episodes:,} episodes)...")
    result = train_ppo.remote(
        num_episodes=num_episodes,
        eval_episodes=eval_episodes,
        seed=seed,
    )
    print(f"PPO training result: {result}")
