"""Keep frozen and validation layouts out of the demonstration data."""

import torch

from coop_rescue import NUM_ACTIONS
from eval.worlds import load_suite
from mappo.demonstration import fit_epoch, record_demonstrations, split_worlds
from mappo.model import Actor


def test_demonstration_split_reserves_validation_and_frozen_starts():
    training, validation = split_worlds()
    training_layouts = {world.scenario.agent_starts for world in training}
    validation_layouts = {world.scenario.agent_starts for world in validation}
    frozen = {world.scenario.agent_starts for world in load_suite("hard")}
    assert training_layouts and validation_layouts
    assert training_layouts.isdisjoint(validation_layouts | frozen)
    assert validation_layouts.isdisjoint(frozen)
    # Every demonstrated layout and timing has both feasible worlds and an
    # infeasible twin with identical initial geometry and commander.
    pairs = {}
    for world in training:
        cfg = world.scenario
        pairs.setdefault(cfg.pair_id, set()).add(cfg.seals)
    assert all(seals == {("A",), ("B",), ("A", "B")} for seals in pairs.values())


def test_imitation_updates_actor_from_legal_recurrent_demonstrations():
    training, _ = split_worlds()
    demo = record_demonstrations(training[:3])
    assert demo.joint_steps > 0
    assert demo.mask.gather(-1, demo.action.unsqueeze(-1)).all()
    torch.manual_seed(0)
    actor = Actor(demo.obs.shape[-1], NUM_ACTIONS)
    original = actor.pi.weight.detach().clone()
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.001)
    loss = fit_epoch(actor, optimizer, demo, batch_size=3, rescue_weight=4.0,
                     generator=torch.Generator().manual_seed(0))
    assert torch.isfinite(torch.tensor(loss))
    assert not torch.equal(original, actor.pi.weight)
