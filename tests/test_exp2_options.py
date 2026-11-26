"""Exp 2 training options: critic warm-up and the decaying demonstration loss."""

from pathlib import Path

import numpy as np
import torch
import yaml

from baselines.scout_rule import ScoutRulePolicy
from coop_rescue import NUM_ACTIONS, RescueParallelEnv, sample_training_scenario
from eval.run import default_worlds
from mappo import train
from mappo.demonstration import record_demonstrations
from mappo.model import Actor, Critic

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "mappo_8x8.yaml"


def _setup(seed=0):
    torch.manual_seed(seed)
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["demonstrations"] = {"episodes_per_minibatch": 2}
    env = RescueParallelEnv()
    env.reset()
    actor, critic = Actor(env.obs_dim, NUM_ACTIONS), Critic(env.state().shape[0])
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=1e-3)
    rng = np.random.default_rng(seed)
    scenarios = [sample_training_scenario(rng, randomize_starts=True, hide_gates_at_start=True) for _ in range(4)]
    batch = train.collect(actor, critic, scenarios, seed=seed)
    return cfg, actor, critic, opt, batch


def _params(module):
    return [p.detach().clone() for p in module.parameters()]


def test_critic_warmup_leaves_the_actor_unchanged():
    cfg, actor, critic, opt, batch = _setup()
    actor_before, critic_before = _params(actor), _params(critic)
    stats = train.ppo_update(actor, critic, opt, batch, cfg, actor_frozen=True)
    assert all(torch.equal(a, b) for a, b in zip(actor_before, _params(actor)))
    assert any(not torch.equal(a, b) for a, b in zip(critic_before, _params(critic)))
    assert stats["pg_loss"] == 0.0 and stats["v_loss"] > 0


def test_demonstration_loss_is_applied_and_logged():
    cfg, actor, critic, opt, batch = _setup()
    demos = record_demonstrations(list(default_worlds("hard"))[:3], ScoutRulePolicy())
    stats = train.ppo_update(actor, critic, opt, batch, cfg, demos=demos, demo_coef=1.0,
                             demo_generator=torch.Generator().manual_seed(0))
    assert stats["demo_loss"] > 0
    # Without demonstrations the logged demo loss is zero and training is unchanged in form.
    assert train.ppo_update(actor, critic, opt, batch, cfg)["demo_loss"] == 0.0


def test_demonstration_coefficient_decays_linearly_then_holds():
    demo_cfg = {"coef_start": 1.0, "coef_end": 0.1, "decay_steps": 100}
    assert train.demonstration_coef(demo_cfg, -5) == 1.0  # still in warm-up
    assert train.demonstration_coef(demo_cfg, 0) == 1.0
    assert abs(train.demonstration_coef(demo_cfg, 50) - 0.55) < 1e-9
    assert abs(train.demonstration_coef(demo_cfg, 100) - 0.1) < 1e-9
    assert abs(train.demonstration_coef(demo_cfg, 10_000) - 0.1) < 1e-9
