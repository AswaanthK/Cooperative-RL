"""T05: every policy runs through one loop; MappoPolicy matches training rollouts."""
import numpy as np
import pytest
import torch

from coop_rescue import AGENT_IDS, RescueParallelEnv, fixture
from coop_rescue.env import WAIT
from coop_rescue.scripted import FIXTURES, reference_report
from eval.policy import MappoPolicy, Policy, RandomPolicy, run_episode
from mappo.model import Critic
from mappo.rollout import collect


class FixturePolicy(Policy):
    """Replays a scripted report fixture through the Policy interface."""

    def __init__(self, name):
        self.plan = FIXTURES[name]["plan"]

    def act(self, env, obs):
        acts = {a: self.plan[a].get(env.t, WAIT) for a in AGENT_IDS}
        return acts, (reference_report(env) if env.t % 4 == 0 else None)

    def final_report(self, env, obs):
        return reference_report(env)


@pytest.mark.parametrize("name", ["A", "B", "C-F", "C-I"])
def test_loop_reproduces_fixture_rewards(name):
    spec = FIXTURES[name]
    env = run_episode(FixturePolicy(name), fixture(spec["seals"], name=name), seed=0)
    assert env.episode_summary()["return"] == pytest.approx(spec["reward"], abs=1e-9)
    if name == "A":
        assert env.final_audit["status"] == "COMPLETE" and env.final_audit["supported"]


class _MaskCheck(RandomPolicy):
    def act(self, env, obs):
        acts, rep = super().act(env, obs)
        for a in AGENT_IDS:
            assert obs[a]["action_mask"][acts[a]]
        return acts, rep


def test_random_policy_legal_and_deterministic():
    scen = fixture(("A", "B"))
    s1 = run_episode(_MaskCheck(seed=3), scen, seed=7).episode_summary()
    s2 = run_episode(_MaskCheck(seed=3), scen, seed=7).episode_summary()
    assert s1 == s2
    assert not s1["any_unsupported_infeasible"]  # UNCERTAIN never needs support


def _state_dim():
    e = RescueParallelEnv()
    e.reset()
    return e.state().shape[0]


@pytest.mark.parametrize("greedy", [True, False])
@pytest.mark.parametrize("seals", [("A",), ("A", "B")])
def test_mappo_policy_matches_training_rollout(seals, greedy):
    pol = MappoPolicy.untrained(seed=0, greedy=greedy)
    scen = fixture(seals, commander=1)
    critic = Critic(_state_dim())
    torch.manual_seed(123)  # same sampling stream: one Categorical draw per tick in both loops
    ref_batch = collect(pol.actor, critic, [scen], seed=11, greedy=greedy)
    torch.manual_seed(123)
    env = run_episode(pol, scen, seed=11)
    assert env.episode_summary() == ref_batch.summaries[0]
    if not greedy:  # sampled actions actually vary, so this is a real step-by-step check
        assert len(np.unique(ref_batch.actions[ref_batch.valid.bool()].numpy())) > 3


def test_mappo_policy_checkpoint_roundtrip(tmp_path):
    pol = MappoPolicy.untrained(seed=1, greedy=True)
    path = tmp_path / "ck.pt"
    torch.save({"actor": pol.actor.state_dict()}, path)
    loaded = MappoPolicy.from_checkpoint(str(path), greedy=True)
    scen = fixture(("B",))
    assert run_episode(pol, scen, 5).episode_summary() == run_episode(loaded, scen, 5).episode_summary()
