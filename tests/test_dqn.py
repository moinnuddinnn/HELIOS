import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from helios.rl.dqn import DQNAgent, QNetwork


def test_network_output_shape():
    model = QNetwork(249, 31)

    observation = torch.zeros(4, 249)

    assert model(observation).shape == (4, 31)


def test_invalid_actions_are_masked():
    agent = DQNAgent(10, 4)

    state = np.zeros(10, dtype=np.float32)

    mask = np.array([False, False, True, False])

    assert agent.select_action(state, mask) == 2

    assert agent.select_action(state, mask, epsilon=1.0) == 2


def test_empty_action_mask():
    agent = DQNAgent(10, 4)

    with pytest.raises(ValueError):
        agent.select_action(
            np.zeros(10, dtype=np.float32),
            np.zeros(4, dtype=bool),
        )


def test_learning_updates_parameters():
    agent = DQNAgent(
        10,
        4,
        batch_size=4,
    )

    state = np.ones(10, dtype=np.float32)
    mask = np.ones(4, dtype=bool)

    before = [parameter.detach().clone() for parameter in agent.online.parameters()]

    for _ in range(8):
        agent.remember(
            state,
            1,
            2.0,
            state,
            False,
            mask,
        )

    loss = agent.learn()

    assert math.isfinite(loss)

    assert any(
        not torch.equal(a, b)
        for a, b in zip(
            before,
            agent.online.parameters(),
            strict=True,
        )
    )


def test_terminal_transition_with_empty_mask():
    agent = DQNAgent(
        10,
        4,
        batch_size=4,
    )

    state = np.zeros(10, dtype=np.float32)

    for _ in range(4):
        agent.remember(
            state,
            0,
            -3.0,
            state,
            True,
            np.zeros(4, dtype=bool),
        )

    assert math.isfinite(agent.learn())
