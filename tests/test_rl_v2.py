"""Test advanced agent mechanisms independently of simulator execution."""

import numpy as np
import pytest
import torch

from helios.rl.v2 import (
    AdvancedAgent,
    PrioritizedReplay,
    SharedDuelingNetwork,
    double_targets,
)


def test_permutation_equivariance():
    torch.manual_seed(1)
    model = SharedDuelingNetwork(3)
    state = torch.randn(2, 33)
    mask = torch.tensor([[True, False, True, True], [True, True, False, True]])
    perm = [2, 0, 1]
    shuffled = torch.cat(
        (state[:, :9], state[:, 9:].reshape(2, 3, 8)[:, perm].reshape(2, 24)), dim=1
    )
    order = [*perm, 3]
    torch.testing.assert_close(
        model(shuffled, mask[:, order]), model(state, mask)[:, order]
    )


def test_double_target_uses_online_selection():
    online = torch.tensor([[2.0, 1.0, 100.0]])
    target = torch.tensor([[3.0, 9.0, 99.0]])
    result = double_targets(
        online,
        target,
        torch.tensor([1.0]),
        torch.tensor([False]),
        torch.tensor([[True, True, False]]),
        0.5,
    )
    torch.testing.assert_close(result, torch.tensor([2.5]))


def test_terminal_no_bootstrap():
    values = torch.tensor([[5.0, 9.0]])
    result = double_targets(
        values,
        values,
        torch.tensor([2.0]),
        torch.tensor([True]),
        torch.tensor([[False, False]]),
        0.99,
    )
    torch.testing.assert_close(result, torch.tensor([2.0]))


def test_nonterminal_no_mask_rejected():
    values = torch.zeros(1, 2)
    with pytest.raises(ValueError, match="Nonterminal"):
        double_targets(
            values,
            values,
            torch.zeros(1),
            torch.tensor([False]),
            torch.zeros(1, 2, dtype=torch.bool),
            0.99,
        )


def test_priorities_and_weights():
    buffer = PrioritizedReplay(4, seed=42, alpha=1.0)
    for i in range(4):
        buffer.add(i)
    buffer.update(np.arange(4), np.array([1.0, 1.0, 1.0, 30.0]))
    indices, _, weights = buffer.sample(2000, 0.5)
    assert (indices == 3).mean() > 0.8
    assert np.all((weights > 0) & (weights <= 1))


def test_replay_bounded():
    buffer = PrioritizedReplay(2)
    for i in range(5):
        buffer.add(i)
    assert set(buffer.items) == {3, 4}


@pytest.mark.parametrize("epsilon", [0.0, 1.0])
def test_masked_action(epsilon):
    agent = AdvancedAgent(2)
    assert (
        agent.select_action(
            np.zeros(25, dtype=np.float32), np.array([False, True, False]), epsilon
        )
        == 1
    )


def test_training_and_serialization(tmp_path):
    torch.set_num_threads(1)
    agent = AdvancedAgent(2, batch_size=4)
    rng = np.random.default_rng(42)
    mask = np.array([True, False, True])
    for _ in range(8):
        state = rng.random(25).astype(np.float32)
        agent.remember(state, mask, 0, 1.0, state, False, mask, 0)
    assert np.isfinite(agent.learn(pretrain=True))
    assert np.isfinite(agent.learn(imitation=0.5))
    path = tmp_path / "model.pt"
    torch.save(agent.online.state_dict(), path)
    restored = SharedDuelingNetwork(2)
    restored.load_state_dict(torch.load(path, weights_only=True))
    x = torch.tensor(state)[None]
    m = torch.tensor(mask)[None]
    torch.testing.assert_close(agent.online(x, m), restored(x, m))
