"""Exp 3 options: layout randomization in the training sampler and the online coach."""

from pathlib import Path

import numpy as np
import torch
import yaml

from baselines.faster_scout import FasterScoutRulePolicy
from coop_rescue import ScenarioConfig, sample_training_scenario
from coop_rescue.oracle import earliest_patient_exit_bound
from curriculum.samplers import UniformSampler
from mappo import train

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "mappo_8x8.yaml"
PLACEMENTS = (((2, 1), (4, 7)), ((5, 1), (3, 7)))


def test_placements_are_off_by_default_and_do_not_change_sampling():
    a = sample_training_scenario(np.random.default_rng(3), randomize_starts=True, hide_gates_at_start=True)
    b = sample_training_scenario(np.random.default_rng(3), randomize_starts=True, hide_gates_at_start=True, placements=())
    assert a == b
    assert (a.kit, a.patient) == (ScenarioConfig().kit, ScenarioConfig().patient)


def test_placements_are_sampled_and_certified():
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(200):
        cfg = sample_training_scenario(rng, seal_ticks=(12, 16), randomize_starts=True, hide_gates_at_start=True,
                                       placements=PLACEMENTS)
        seen.add((cfg.kit, cfg.patient))
        assert earliest_patient_exit_bound(cfg) > cfg.seal_tick
    assert seen == set(PLACEMENTS)


def test_uniform_sampler_reads_yaml_placements():
    scenarios = yaml.safe_load(CONFIG.read_text())["scenarios"]
    scenarios["placements"] = [[list(k), list(p)] for k, p in PLACEMENTS]
    cfg = UniformSampler(scenarios).sample(np.random.default_rng(1))
    assert (cfg.kit, cfg.patient) in PLACEMENTS


def _batch(coach):
    torch.manual_seed(0)
    from coop_rescue import NUM_ACTIONS, RescueParallelEnv
    from mappo.model import Actor, Critic

    env = RescueParallelEnv()
    env.reset()
    actor, critic = Actor(env.obs_dim, NUM_ACTIONS), Critic(env.state().shape[0])
    rng = np.random.default_rng(0)
    scenarios = [sample_training_scenario(rng, randomize_starts=True, hide_gates_at_start=True) for _ in range(3)]
    return actor, critic, train.collect(actor, critic, scenarios, seed=0, coach_factory=coach)


def test_collect_without_coach_has_no_labels():
    _, _, batch = _batch(None)
    assert batch.coach_actions is None and batch.coach_valid is None


def test_coach_labels_are_legal_and_do_not_change_the_rollout():
    _, _, plain = _batch(None)
    actor, critic, coached = _batch(FasterScoutRulePolicy)
    # The coach only observes: actions, rewards and outcomes are identical.
    assert torch.equal(plain.actions, coached.actions) and torch.equal(plain.rewards, coached.rewards)
    valid = coached.coach_valid > 0
    assert valid.any()
    labels = coached.coach_actions[valid]
    assert coached.mask[valid].gather(-1, labels[:, None]).all()  # every usable label is a legal action
    assert (coached.coach_valid <= coached.active).all()  # labels only where the agent acts


def test_coach_loss_is_logged_and_applied():
    actor, critic, batch = _batch(FasterScoutRulePolicy)
    cfg = yaml.safe_load(CONFIG.read_text())
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=1e-3)
    stats = train.ppo_update(actor, critic, opt, batch, cfg, coach_coef=1.0)
    assert stats["coach_loss"] > 0 and 0.0 <= stats["coach_agreement"] <= 1.0


def test_teacher_d_layouts_has_placement_bins_and_a_real_cap():
    from curriculum.samplers import SAMPLERS

    scenarios = yaml.safe_load(CONFIG.read_text())["scenarios"]
    scenarios.update(seal_ticks=[12, 16], placements=[[list(k), list(p)] for k, p in PLACEMENTS])
    teacher = SAMPLERS["teacher_d_layouts"](scenarios, pairs_per_bin=1, sampling_cap=0.25)
    assert len(teacher.priority.scores) == 4  # 2 seal ticks x 1 fire interval x 2 placements
    cfg = teacher.sample(np.random.default_rng(0))
    assert (cfg.kit, cfg.patient) in PLACEMENTS
    for b, probes in teacher.probes.items():  # probes use the bin's placement and timing
        assert all((p.kit, p.patient) == PLACEMENTS[b[2]] and p.seal_tick == b[0] for p in probes)


def test_self_imitation_buffer_and_loss():
    actor, critic, batch = _batch(None)
    buffer = train.SelfImitationBuffer(capacity=2)
    buffer.add(batch, gamma=0.99, scale=0.1)
    assert len(buffer.episodes) == 2  # capacity keeps the most recent episodes
    ep = buffer.episodes[-1]
    rewards = batch.rewards[: ep["returns"].shape[0], -1] * 0.1
    assert torch.isclose(ep["returns"][-1], rewards[-1])  # last return-to-go is the last reward
    sample = buffer.sample(3, torch.Generator().manual_seed(0))
    loss, policy_part, positive = train.self_imitation_loss(actor, critic, sample, beta_value=0.01)
    assert torch.isfinite(loss) and 0.0 <= positive <= 1.0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in actor.parameters())
