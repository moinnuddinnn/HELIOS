"""Shared-worker dueling Double DQN with prioritized replay."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SharedDuelingNetwork(nn.Module):
    """Score each worker using shared parameters and pooled context."""

    def __init__(self, worker_count):
        super().__init__()
        self.worker_count = worker_count
        self.encoder = nn.Sequential(
            nn.Linear(17, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU()
        )
        self.advantage = nn.Sequential(nn.Linear(73, 64), nn.ReLU(), nn.Linear(64, 1))
        self.value = nn.Sequential(nn.Linear(41, 64), nn.ReLU(), nn.Linear(64, 1))
        self.defer = nn.Sequential(nn.Linear(41, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, states, masks):
        jobs = states[:, :9]
        workers = states[:, 9:].reshape(-1, self.worker_count, 8)
        expanded = jobs[:, None, :].expand(-1, self.worker_count, -1)
        encoded = self.encoder(torch.cat((workers, expanded), dim=-1))
        context = torch.cat((jobs, encoded.mean(dim=1)), dim=-1)
        global_features = context[:, None, :].expand(-1, self.worker_count, -1)
        advantages = self.advantage(
            torch.cat((encoded, global_features), dim=-1)
        ).squeeze(-1)
        advantages = torch.cat((advantages, self.defer(context)), dim=1)
        center = (advantages * masks).sum(dim=1, keepdim=True) / masks.sum(
            dim=1, keepdim=True
        ).clamp(min=1)
        return self.value(context) + advantages - center


def double_targets(online, target, rewards, dones, masks, gamma):
    """Online network selects; target network evaluates."""
    if torch.any(~dones & ~masks.any(dim=1)):
        raise ValueError("Nonterminal transition has no valid action")
    selected = online.masked_fill(~masks, -torch.inf).argmax(dim=1)
    future = target.gather(1, selected[:, None]).squeeze(1)
    return rewards + gamma * torch.where(dones, torch.zeros_like(future), future)


class PrioritizedReplay:
    """Proportional replay with replacement and importance weights."""

    def __init__(self, capacity=20000, seed=42, alpha=0.6):
        if capacity < 1 or not 0 <= alpha <= 1:
            raise ValueError("Invalid replay parameters")
        self.capacity = capacity
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)
        self.items = []
        self.priorities = np.zeros(capacity, dtype=np.float64)
        self.position = 0

    def add(self, item):
        n = len(self.items)
        priority = max(1.0, float(self.priorities[:n].max())) if n else 1.0
        if n < self.capacity:
            self.items.append(item)
        else:
            self.items[self.position] = item
        self.priorities[self.position] = priority
        self.position = (self.position + 1) % self.capacity

    def sample(self, count, beta):
        n = len(self.items)
        if not n or count < 1 or not 0 <= beta <= 1:
            raise ValueError("Invalid sampling parameters")
        probabilities = self.priorities[:n] ** self.alpha
        probabilities /= probabilities.sum()
        indices = self.rng.choice(n, size=count, p=probabilities, replace=True)
        weights = (n * probabilities[indices]) ** (-beta)
        weights /= weights.max()
        return indices, [self.items[i] for i in indices], weights

    def update(self, indices, errors):
        # Multiple samples of one transition are allowed; last update is equivalent
        # for identical transitions in the same deterministic network batch.
        self.priorities[indices] = np.clip(np.abs(errors) + 1e-5, 1e-5, 100.0)


class AdvancedAgent:
    def __init__(self, worker_count, seed=42, batch_size=64, capacity=20000):
        if min(worker_count, batch_size) < 1 or capacity < batch_size:
            raise ValueError("Invalid agent configuration")
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.worker_count = worker_count
        self.online = SharedDuelingNetwork(worker_count)
        self.target = SharedDuelingNetwork(worker_count)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.AdamW(self.online.parameters(), lr=0.0005)
        self.replay = PrioritizedReplay(capacity, seed)
        self.batch_size = batch_size
        self.updates = 0

    def select_action(self, state, mask, epsilon=0.0):
        valid = np.flatnonzero(mask)
        if not len(valid):
            raise ValueError("No eligible action")
        if self.rng.random() < epsilon:
            return int(self.rng.choice(valid))
        with torch.no_grad():
            x = torch.as_tensor(state, dtype=torch.float32)[None]
            m = torch.as_tensor(mask, dtype=torch.bool)[None]
            return int(self.online(x, m).masked_fill(~m, -torch.inf).argmax())

    def remember(
        self, state, mask, action, reward, next_state, done, next_mask, expert
    ):
        if not mask[action] or not mask[expert]:
            raise ValueError("Invalid action or expert label")
        self.replay.add(
            (
                state.copy(),
                mask.copy(),
                action,
                reward,
                next_state.copy(),
                done,
                next_mask.copy(),
                expert,
            )
        )

    def learn(self, beta=0.4, imitation=0.0, pretrain=False):
        if len(self.replay.items) < self.batch_size:
            return None
        idx, rows, weights = self.replay.sample(self.batch_size, beta)
        states, masks, actions, rewards, next_states, dones, next_masks, expert = zip(
            *rows, strict=True
        )
        x = torch.as_tensor(np.stack(states), dtype=torch.float32)
        m = torch.as_tensor(np.stack(masks), dtype=torch.bool)
        nx = torch.as_tensor(np.stack(next_states), dtype=torch.float32)
        nm = torch.as_tensor(np.stack(next_masks), dtype=torch.bool)
        a = torch.tensor(actions, dtype=torch.long)
        e = torch.tensor(expert, dtype=torch.long)
        r = torch.tensor(rewards, dtype=torch.float32)
        d = torch.tensor(dones, dtype=torch.bool)
        w = torch.as_tensor(weights, dtype=torch.float32)
        q = self.online(x, m)
        chosen = q.gather(1, a[:, None]).squeeze(1)
        with torch.no_grad():
            target = double_targets(
                self.online(nx, nm), self.target(nx, nm), r, d, nm, 0.99
            )
        td = chosen - target
        bc = F.cross_entropy(q.masked_fill(~m, -torch.inf), e, reduction="none")
        loss = (
            bc.mean()
            if pretrain
            else (w * F.smooth_l1_loss(chosen, target, reduction="none")).mean()
            + imitation * bc.mean()
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        if not pretrain:
            self.replay.update(idx, td.detach().numpy())
        self.updates += 1
        if self.updates % 100 == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())
