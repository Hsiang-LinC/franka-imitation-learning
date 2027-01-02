"""Which action runs at every step under a simulated inference delay (#39)."""

import types

import numpy as np
import pytest
import torch

import franka_il.rollout as R


class Policy:
    """Chunk n (0, 1, ...) predicts the values 100 * n + index."""

    def reset(self):
        self.n = -1
        self.old = []

    def predict_action_chunk(self, batch, inference_delay=None, prev_chunk_left_over=None):
        self.n += 1
        self.old.append(prev_chunk_left_over)
        return (100.0 * self.n + torch.arange(50.0)).reshape(1, 50, 1)


def executed(monkeypatch, method, delay, horizon=24):
    sim = types.SimpleNamespace(get_state=lambda: np.zeros(1))
    env = types.SimpleNamespace(env=types.SimpleNamespace(sim=sim),
                                step=lambda a: ({}, 0, False, {"is_success": {"task": False}}))
    monkeypatch.setattr(R, "reset_episode", lambda env: ({}, {"states": np.zeros(1)}))
    monkeypatch.setattr(R, "policy_observation", lambda observation, task: {})
    monkeypatch.setattr(R, "simulator_action", lambda action, absolute: action[0])
    policy = Policy()
    episode = R.run_delayed_episode(env, policy, lambda x: x, lambda x: x, method=method, delay=delay,
                                    horizon=horizon)
    return episode["actions"][:, 0].astype(int).tolist(), policy


def test_no_delay(monkeypatch):
    steps, _ = executed(monkeypatch, "async", 0)
    assert steps == [*range(8), *range(100, 108), *range(200, 208)]


def test_sync_holds_the_last_action(monkeypatch):
    steps, _ = executed(monkeypatch, "sync", 4)
    assert steps == [*range(8), *[7] * 4, *range(100, 108), *[107] * 4]


@pytest.mark.parametrize("method", ["async", "rtc"])
def test_async_follows_the_old_chunk_then_skips(monkeypatch, method):
    steps, policy = executed(monkeypatch, method, 4)
    assert steps == [*range(8), *range(8, 12), *range(104, 108), *range(108, 112), *range(204, 208)]
    if method == "rtc":  # guidance starts at the action due at the observation
        assert policy.old[1][0, 0, 0] == 8


def test_delay_equal_to_the_executed_horizon(monkeypatch):
    steps, _ = executed(monkeypatch, "async", 8)
    assert steps == [*range(8), *range(8, 16), *range(108, 116)]


def test_moving_nut_with_limits_is_rejected():
    with pytest.raises(ValueError, match="cannot be combined"):
        R.run_delayed_episode(None, Policy(), None, None, method="async", delay=0, nut_speed=0.01, limited=True)
