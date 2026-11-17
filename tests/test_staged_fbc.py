"""Check the treatment boundary, probe split, and staged training integration."""

import json
from pathlib import Path

import numpy as np
import yaml

from coop_rescue import RescueParallelEnv, ScenarioConfig
from coop_rescue.env import RESCUE, TREATMENT_TICKS
from curriculum.probes import ProbeResult
from curriculum.staged import STAGES, TeacherStagedFBC
from eval.worlds import load_suite
from mappo import train

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "mappo_8x8.yaml"


def test_final_treatment_start_and_reserved_worlds():
    cfg = yaml.safe_load(CONFIG.read_text())
    teacher = TeacherStagedFBC(cfg["scenarios"], checkpoints_per_context=2, probes_per_context=2)
    start = teacher.probes[(12, 6)][0]
    env = RescueParallelEnv()
    obs, _ = start.restore(env)
    assert start.stage == "treatment_finish"
    assert env.t == start.tick and env.patient_state == "waiting"
    assert env.treatment == TREATMENT_TICKS - 1
    actions = {agent: RESCUE for agent, seen in obs.items() if seen["action_mask"][RESCUE]}
    env.step(actions)
    assert env.patient_state == "carried"

    hard = {world.scenario.agent_starts for world in load_suite("hard")}
    probe_layouts = {start.scenario.agent_starts for starts in teacher.probes.values() for start in starts}
    assert len(probe_layouts) == 4 and not (probe_layouts & hard)
    rng = np.random.default_rng(4)
    for _ in range(120):
        sampled = teacher.sample_start(rng)
        scenario = sampled if isinstance(sampled, ScenarioConfig) else sampled.scenario
        assert scenario.agent_starts not in probe_layouts | hard
        if scenario.stratum == "I":
            assert isinstance(sampled, ScenarioConfig)

    teacher.update([{"bin": key, "feasible_completion": rate}
                    for key, rate in zip(teacher.probes, (1.0, 0.25), strict=True)])
    assert teacher.stage == STAGES[0]
    for stage in STAGES:
        assert teacher.stage == stage
        teacher.update([{"bin": key, "feasible_completion": 0.5} for key in teacher.probes])
    assert teacher.stage == "tick_zero"
    assert all(isinstance(start, ScenarioConfig) for starts in teacher.probes.values() for start in starts)
    assert all(isinstance(teacher.sample_start(rng), ScenarioConfig) for _ in range(30))


def test_trainer_refreshes_probes_after_each_stage(tmp_path, monkeypatch):
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(episodes_per_iter=12, ppo_epochs=1, num_minibatches=1, probe_every=1)
    config = tmp_path / "pilot.yaml"
    config.write_text(yaml.safe_dump(cfg))
    probed = []

    def complete_probes(actor, critic, probes, seed):
        first = next(iter(probes.values()))[0]
        probed.append("tick_zero" if isinstance(first, ScenarioConfig) else first.stage)
        return ProbeResult([{"bin": key, "feasible_completion": 1.0} for key in probes], 100)

    monkeypatch.setattr(train, "run_probes", complete_probes)
    monkeypatch.chdir(tmp_path)
    run = train.main(["--config", str(config), "--sampler", "teacher_fbc_staged", "--run-name", "staged-smoke",
                      "--iterations", "4", "--threads", "1"])
    rows = [json.loads(row) for row in (run / "metrics.jsonl").read_text().splitlines()]
    assert probed == list(STAGES)
    assert [row["probed_stage"] for row in rows] == probed
    assert rows[0]["curriculum_stage"] == STAGES[1]
    assert rows[-1]["probe_steps"] == 400
    assert "treatment_finish" in rows[0]["by_start_stage"]
    for row in rows:
        assert sum(c["episodes"] for c in row["by_start_stage"].values()) == cfg["episodes_per_iter"]
    assert set(rows[-1]["by_start_stage"]) == {"tick_zero_feasible", "tick_zero_infeasible"}
