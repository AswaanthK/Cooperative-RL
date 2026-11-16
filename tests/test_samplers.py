"""T37: the default sampler must reproduce the previous training draws."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from coop_rescue import sample_training_scenario
from curriculum.samplers import UniformSampler
from mappo.train import main

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("hide_gates", [None, True])
def test_uniform_sampler_preserves_the_legacy_seed_stream(hide_gates):
    options = {
        "p_infeasible": 0.55, "seal_ticks": [12, 16], "fire_intervals": [6, 8],
        "randomize_commander": True, "randomize_starts": True,
    }
    if hide_gates is not None:
        options["hide_gates_at_start"] = hide_gates
    sampler = UniformSampler(options)
    rng = np.random.default_rng(19)
    legacy_rng = np.random.default_rng(19)

    for _ in range(3):  # several training batches, each followed by a rollout seed draw
        sample = [sampler.sample(rng) for _ in range(12)]
        legacy = [sample_training_scenario(
            legacy_rng, p_infeasible=0.55, seal_ticks=(12, 16), fire_intervals=(6, 8),
            randomize_commander=True, randomize_starts=True, hide_gates_at_start=bool(hide_gates),
        ) for _ in range(12)]
        assert sample == legacy
        assert rng.integers(1 << 30) == legacy_rng.integers(1 << 30)
        sampler.update([{"feasible_completion": 0.5, "infeasible_salvage": 1.0}])


def test_train_accepts_and_records_the_sampler(tmp_path, monkeypatch):
    cfg = yaml.safe_load((REPO / "configs" / "mappo_8x8.yaml").read_text())
    cfg.update(episodes_per_iter=2, ppo_epochs=1, num_minibatches=1, sampler="invalid")
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="2"):
        main(["--config", str(path)])
    run = main(["--config", str(path), "--sampler", "uniform", "--iterations", "1", "--threads", "1"])
    assert yaml.safe_load((run / "config.yaml").read_text())["sampler"] == "uniform"
    assert (run / "checkpoint.pt").is_file()
