"""CPU-compatible masked Deep Q-Network for HELIOS."""

import random
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class QNetwork(nn.Module):
    """Neural approximation of the scheduling action-value function."""

    def __init__(self, observation_size, action_count):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(observation_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_count),
        )

    def forward(self, observation):
        return self.network(observation)


@dataclass(frozen=True)
class Transition:
    """One experience stored in the replay buffer."""

    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    next_mask: np.ndarray


class DQNAgent:
    """Deep Q-learning with valid-action masking."""

    def __init__(
        self,
        observation_size,
        action_count,
        seed=42,
        learning_rate=0.001,
        gamma=0.99,
        capacity=20000,
        batch_size=64,
        target_interval=100,
    ):
        if min(capacity, batch_size, target_interval) < 1:
            raise ValueError("Invalid training configuration")

        if capacity < batch_size:
            raise ValueError("Replay capacity must cover batch size")

        torch.manual_seed(seed)

        self.rng = random.Random(seed)

        self.observation_size = observation_size
        self.action_count = action_count

        self.online = QNetwork(
            observation_size,
            action_count,
        )

        self.target = QNetwork(
            observation_size,
            action_count,
        )

        self.target.load_state_dict(self.online.state_dict())

        self.target.eval()

        self.optimizer = torch.optim.Adam(
            self.online.parameters(),
            lr=learning_rate,
        )

        self.memory = deque(maxlen=capacity)
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_interval = target_interval
        self.updates = 0

    def select_action(self, state, mask, epsilon=0.0):
        """Choose an eligible computational action."""

        valid = np.flatnonzero(mask)

        if len(valid) == 0:
            raise ValueError("No valid scheduling action")

        if self.rng.random() < epsilon:
            return int(self.rng.choice(valid.tolist()))

        with torch.no_grad():
            observation = torch.as_tensor(
                state,
                dtype=torch.float32,
            ).unsqueeze(0)

            values = self.online(observation)[0]

            valid_mask = torch.as_tensor(
                mask,
                dtype=torch.bool,
            )

            values = values.masked_fill(
                ~valid_mask,
                float("-inf"),
            )

            return int(values.argmax().item())

    def remember(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        next_mask,
    ):
        """Store an independent copy of a scheduling transition."""

        self.memory.append(
            Transition(
                state=np.array(state, copy=True),
                action=int(action),
                reward=float(reward),
                next_state=np.array(next_state, copy=True),
                done=bool(done),
                next_mask=np.array(next_mask, copy=True),
            )
        )

    def learn(self):
        """Perform one neural-network optimization step."""

        if len(self.memory) < self.batch_size:
            return None

        batch = self.rng.sample(
            list(self.memory),
            self.batch_size,
        )

        states = torch.as_tensor(
            np.stack([item.state for item in batch]),
            dtype=torch.float32,
        )

        actions = torch.tensor(
            [item.action for item in batch],
            dtype=torch.long,
        )

        rewards = torch.tensor(
            [item.reward for item in batch],
            dtype=torch.float32,
        )

        next_states = torch.as_tensor(
            np.stack([item.next_state for item in batch]),
            dtype=torch.float32,
        )

        dones = torch.tensor(
            [item.done for item in batch],
            dtype=torch.bool,
        )

        masks = torch.as_tensor(
            np.stack([item.next_mask for item in batch]),
            dtype=torch.bool,
        )

        if torch.any(~dones & ~masks.any(dim=1)):
            raise ValueError("Nonterminal transition has no valid next action")

        values = (
            self.online(states)
            .gather(
                1,
                actions.unsqueeze(1),
            )
            .squeeze(1)
        )

        with torch.no_grad():
            next_values = self.target(next_states).masked_fill(
                ~masks,
                float("-inf"),
            )

            best_next = next_values.max(dim=1).values

            best_next = torch.where(
                dones,
                torch.zeros_like(best_next),
                best_next,
            )

            targets = rewards + self.gamma * best_next

        loss = F.smooth_l1_loss(
            values,
            targets,
        )

        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite DQN loss")

        self.optimizer.zero_grad()
        loss.backward()

        nn.utils.clip_grad_norm_(
            self.online.parameters(),
            max_norm=10.0,
        )

        self.optimizer.step()

        self.updates += 1

        if self.updates % self.target_interval == 0:
            self.target.load_state_dict(self.online.state_dict())

        return float(loss.item())
