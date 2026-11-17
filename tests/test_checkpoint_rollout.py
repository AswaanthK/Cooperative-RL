"""T45: a mixed batch restores a training checkpoint on its real clock."""
import numpy as np
import pytest
import torch

from coop_rescue import AGENT_IDS, NUM_ACTIONS, RescueParallelEnv, fixture
from curriculum.checkpoints import checkpoints_from_fixture
from mappo.model import Actor, Critic
from mappo.rollout import collect


def test_checkpoint_rollout_restores_observations_and_charges_only_the_suffix():
    carry = checkpoints_from_fixture("A", seed=7)[-1]
    expected = RescueParallelEnv()
    obs, _ = carry.restore(expected)
    full = fixture(seals=("A", "B"), name="tick-zero")
    actor = Actor(expected.obs_dim, NUM_ACTIONS)
    critic = Critic(expected.state().shape[0])

    torch.manual_seed(42)
    batch = collect(actor, critic, [full, carry], seed=11)
    np.testing.assert_array_equal(batch.obs[0, 1].numpy(), [obs[a]["obs"] for a in AGENT_IDS])
    np.testing.assert_array_equal(batch.mask[0, 1].numpy(), [obs[a]["action_mask"] for a in AGENT_IDS])
    np.testing.assert_array_equal(batch.state[0, 1].numpy(), expected.state())
    assert batch.report_step[0, 0].any()
    assert not batch.report_step[0, 1].any()  # the carry checkpoint is tick 23
    for i, summary in enumerate(batch.summaries):
        assert summary["ticks_charged"] == int(batch.valid[:, i].sum())
        assert summary["return"] == pytest.approx(float(batch.rewards[:, i].sum()), abs=1e-5)
    assert batch.summaries[1]["ticks_charged"] <= expected.cfg.horizon - carry.tick
