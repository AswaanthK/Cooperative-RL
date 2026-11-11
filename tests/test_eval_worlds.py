"""The frozen evaluation suite must keep the same matched, balanced trials."""
from collections import Counter

from coop_rescue import AGENT_IDS
from coop_rescue.oracle import earliest_patient_exit_bound
from eval.worlds import load_worlds


def test_frozen_worlds_are_deterministic(monkeypatch, tmp_path):
    worlds = load_worlds()
    monkeypatch.chdir(tmp_path)
    assert load_worlds() == worlds
    assert len(set(worlds)) == len(worlds) == 90


def test_frozen_worlds_match_seeds_and_rotate_commanders():
    seals = {"F-A": ("A",), "F-B": ("B",), "I": ("A", "B")}
    worlds = load_worlds()
    trials = {name: [] for name in seals}
    for world in worlds:
        scenario = world.scenario
        assert scenario.seals == seals[scenario.name]
        assert scenario.stratum == scenario.name[0]
        assert scenario.seal_tick < earliest_patient_exit_bound(scenario)
        trials[scenario.name].append((world.seed, scenario.commander, scenario.pair_id))

    assert trials["F-A"] == trials["F-B"] == trials["I"]
    assert len({seed for seed, _, _ in trials["I"]}) == 30
    assert Counter(commander for _, commander, _ in trials["I"]) == dict.fromkeys(range(len(AGENT_IDS)), 10)
