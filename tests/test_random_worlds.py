"""T55: the randomized frozen evaluation suite is varied, matched, and reproducible."""
import json

import pytest
from collections import Counter

from coop_rescue import AGENT_IDS
from coop_rescue.config import gates_visible_from
from coop_rescue.oracle import earliest_patient_exit_bound
from eval.make_random_worlds import main as generate
from eval.worlds import HARD_WORLDS_PATH, RANDOM_WORLDS_PATH, load_suite


def test_random_suite_is_matched_and_varied():
    worlds = load_suite("random")
    assert len(worlds) == 90
    by_name = {}
    for w in worlds:
        sc = w.scenario
        assert sc.seal_tick < earliest_patient_exit_bound(sc)
        assert not any(gates_visible_from(sc, p) for p in sc.agent_starts)
        by_name.setdefault(sc.name, []).append((w.seed, sc.commander, sc.agent_starts))
    assert set(by_name) == {"R-F-A", "R-F-B", "R-I"}
    assert by_name["R-F-A"] == by_name["R-F-B"] == by_name["R-I"]  # matched across strata
    trials = by_name["R-I"]
    assert len({starts for _, _, starts in trials}) == 30  # 30 physically distinct start sets
    assert Counter(c for _, c, _ in trials) == dict.fromkeys(range(len(AGENT_IDS)), 10)


def test_fixture_suite_unchanged_and_seeds_disjoint():
    fixture, random = load_suite("fixture"), load_suite("random")
    assert len(fixture) == 90 and len(load_suite("all")) == 270
    assert not {w.seed for w in fixture} & {w.seed for w in random}


@pytest.mark.parametrize("suite,path", [("random", RANDOM_WORLDS_PATH), ("hard", HARD_WORLDS_PATH)])
def test_generator_reproduces_committed_file(tmp_path, suite, path):
    out = tmp_path / "w.json"
    generate(["--suite", suite, "--out", str(out)])
    assert json.loads(out.read_text()) == json.loads(path.read_text())
