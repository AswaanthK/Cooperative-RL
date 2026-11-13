"""T20: unit tests for compute_gae and ppo_update.

Covers shapes, discounting, terminal handling (no bootstrapping or reward leak
past the end of an episode), and that inactive agents (sheltered or dead) do not
influence the policy update.
"""
import copy

import numpy as np
import pytest
import torch

from coop_rescue import NUM_ACTIONS, fixture
from mappo.model import Actor, Critic
from mappo.rollout import NA, Batch, collect
from mappo.train import compute_gae, ppo_update

CFG = dict(gamma=0.99, gae_lambda=0.95, reward_scale=1.0, clip=0.2, entropy_coef=0.01, value_coef=0.5,
           status_coef=0.1, status_loss_on="commander", max_grad_norm=0.5, ppo_epochs=2, num_minibatches=1)


def synthetic_batch(rewards, valid, values=None, active=None) -> Batch:
    """Batch with T steps and B=len(rewards[0]) envs; only fields GAE/PPO read matter."""
    r = torch.tensor(rewards, dtype=torch.float32)
    T, B = r.shape
    v = torch.zeros(T, B, NA) if values is None else torch.tensor(values, dtype=torch.float32)
    z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt)
    return Batch(
        obs=z(T, B, NA, 4), prev_status=z(T, B, NA, 4), mask=torch.ones(T, B, NA, NUM_ACTIONS, dtype=torch.bool),
        state=z(T, B, 5), actions=z(T, B, NA, dt=torch.long), logp=z(T, B, NA), values=v, rewards=r,
        valid=torch.tensor(valid, dtype=torch.float32), active=torch.ones(T, B, NA) if active is None else active,
        status_target=z(T, B, NA, dt=torch.long), report_step=z(T, B, NA), summaries=[],
    )


# ------------------------------------------------------------------ GAE
def test_gae_shapes():
    b = synthetic_batch([[1.0, 0.0]] * 5, [[1, 1]] * 5)
    adv, ret = compute_gae(b, 0.99, 0.95, 1.0)
    assert adv.shape == ret.shape == (5, 2, NA)


def test_gae_discounting_with_zero_values():
    # gamma=0.5, lambda=1, V=0 -> advantage = discounted return-to-go
    b = synthetic_batch([[0.0], [0.0], [4.0]], [[1], [1], [1]])
    adv, ret = compute_gae(b, 0.5, 1.0, 1.0)
    expected = torch.tensor([1.0, 2.0, 4.0])
    for i in range(NA):
        torch.testing.assert_close(adv[:, 0, i], expected)
    torch.testing.assert_close(ret, adv)  # returns = adv + V with V = 0


def test_gae_terminal_no_bootstrap_and_no_reward_leak():
    # Episode ends after t=2 (valid=0 at t=3). The large reward and value at the
    # padded step t=3 must not leak into earlier advantages.
    values = np.zeros((4, 1, NA), np.float32)
    values[3] = 100.0
    b = synthetic_batch([[1.0], [0.0], [0.0], [50.0]], [[1], [1], [1], [0]], values=values)
    adv, _ = compute_gae(b, 1.0, 1.0, 1.0)
    torch.testing.assert_close(adv[:, 0, 0], torch.tensor([1.0, 0.0, 0.0, 0.0]))


def test_gae_lambda_zero_is_one_step_td():
    values = np.zeros((3, 1, NA), np.float32)
    values[:, 0, :] = np.array([[1.0], [2.0], [3.0]])
    b = synthetic_batch([[0.5], [0.5], [0.5]], [[1], [1], [1]], values=values)
    adv, _ = compute_gae(b, 0.9, 0.0, 1.0)
    expected = torch.tensor([0.5 + 0.9 * 2.0 - 1.0, 0.5 + 0.9 * 3.0 - 2.0, 0.5 - 3.0])
    torch.testing.assert_close(adv[:, 0, 0], expected)


def test_gae_reward_scale():
    b = synthetic_batch([[2.0]], [[1]])
    adv, _ = compute_gae(b, 0.99, 0.95, 0.1)
    torch.testing.assert_close(adv[0, 0], torch.full((NA,), 0.2))


# ------------------------------------------------------------------ PPO
@pytest.fixture(scope="module")
def real_batch():
    torch.manual_seed(0)
    from coop_rescue import RescueParallelEnv
    probe = RescueParallelEnv()
    probe.reset()
    actor, critic = Actor(probe.obs_dim, NUM_ACTIONS), Critic(probe.state().shape[0])
    scen = [fixture(("A",)), fixture(("A", "B")), fixture(("B",)), fixture(("A", "B"))]
    return actor, critic, collect(actor, critic, scen, seed=3)


def _update(actor, critic, batch, seed=0):
    actor, critic = copy.deepcopy(actor), copy.deepcopy(critic)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=1e-3)
    torch.manual_seed(seed)  # fixes the minibatch permutation
    stats = ppo_update(actor, critic, opt, batch, CFG)
    return actor, stats


def test_ppo_update_runs_and_changes_actor(real_batch):
    actor, critic, batch = real_batch
    new_actor, stats = _update(actor, critic, batch)
    assert set(stats) >= {"pg_loss", "v_loss", "entropy", "status_ce", "approx_kl"}
    assert all(np.isfinite(v) for v in stats.values())
    changed = any(not torch.equal(p, q) for p, q in zip(actor.parameters(), new_actor.parameters()))
    assert changed


def test_inactive_agent_steps_do_not_affect_policy(real_batch):
    actor, critic, batch = real_batch
    # Mark agent 2 inactive everywhere, then scramble its actions and old log-probs.
    # If masking works, the update is identical with or without the scramble.
    b1 = copy.copy(batch)
    b1.active = batch.active.clone()
    b1.active[:, :, 2] = 0
    b2 = copy.copy(b1)
    g = torch.Generator().manual_seed(1)
    b2.actions = batch.actions.clone()
    b2.actions[:, :, 2] = torch.randint(0, NUM_ACTIONS, b2.actions[:, :, 2].shape, generator=g)
    b2.logp = batch.logp.clone()
    b2.logp[:, :, 2] = -5.0
    a1, _ = _update(actor, critic, b1)
    a2, _ = _update(actor, critic, b2)
    for p, q in zip(a1.parameters(), a2.parameters()):
        torch.testing.assert_close(p, q)


def test_padded_steps_after_episode_end_are_ignored(real_batch):
    actor, critic, batch = real_batch
    ends = batch.valid.sum(0).long()  # episode length per env
    assert (ends < batch.valid.shape[0]).any(), "need at least one episode shorter than the horizon"
    b2 = copy.copy(batch)
    b2.rewards = batch.rewards.clone()
    b2.actions = batch.actions.clone()
    pad = batch.valid == 0
    b2.rewards[pad] = 123.0
    b2.actions[pad] = 0
    a1, _ = _update(actor, critic, batch)
    a2, _ = _update(actor, critic, b2)
    for p, q in zip(a1.parameters(), a2.parameters()):
        torch.testing.assert_close(p, q)
