"""T06: the generic evaluator works for any Policy and writes aggregator-ready JSON."""
import json

import pytest
import torch

from eval.policy import MappoPolicy, Policy
from eval.run import build_policy, evaluate, fallback_worlds, main


def test_evaluate_shape_and_matching():
    worlds = fallback_worlds(trials=2)
    res = evaluate(build_policy("random", seed=0), worlds)
    assert res["n_episodes"] == 6
    assert set(res["by_scenario"]) == {"F-A", "F-B", "I"}
    # strata split correctly: no feasible-only metric on I, no salvage on F
    assert res["by_scenario"]["I"]["feasible_completion"] is None
    assert res["by_scenario"]["F-A"]["infeasible_salvage"] is None
    assert res["overall"]["return"] is not None
    # deterministic for a fixed policy seed
    assert evaluate(build_policy("random", seed=0), worlds) == res


def test_cli_random_and_mappo(tmp_path, capsys):
    out = main(["--policy", "random", "--limit", "3"])
    assert out["n_episodes"] == 3
    assert json.loads(capsys.readouterr().out)["policy"] == "random"

    ck = tmp_path / "run" / "checkpoint.pt"
    ck.parent.mkdir()
    torch.save({"actor": MappoPolicy.untrained(seed=0).actor.state_dict()}, ck)
    main(["--policy", "mappo", "--ckpt", str(ck), "--limit", "3", "--greedy"])
    saved = json.loads((ck.parent / "eval.json").read_text())
    # the shape analysis.aggregate reads
    assert {"overall", "by_scenario"} <= set(saved) and saved["n_episodes"] == 3


def test_module_class_policy():
    pol = build_policy("tests.test_eval_run:_Waiter")
    res = evaluate(pol, fallback_worlds(trials=1))
    assert res["overall"]["packets"] == 0  # WAIT-only team never transmits


def test_rejects_non_policy():
    with pytest.raises(SystemExit):
        build_policy("collections:OrderedDict")


class _Waiter(Policy):
    def act(self, env, obs):
        return {a: 4 for a in obs}, None  # 4 == WAIT
