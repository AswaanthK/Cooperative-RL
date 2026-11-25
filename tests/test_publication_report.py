"""Test the report with frozen paired worlds and independently verified job files."""

import hashlib
import json

import pytest

from analysis.publication_report import _verify_receipt, build_report, expected_jobs, main


def _write(path, data):
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _study(root):
    manifest = {
        "confirmation_seeds": [200, 201, 202],
        "pilot_seeds": [100, 101, 102],
        "long_seeds": [200, 201, 202],
        "case_ids": {suite: ["pair-1", "pair-2"] for suite in ("nominal", "shifted", "validation")},
        "action_seeds": [0, 1, 2],
        "steps": {"confirmation": 200_000, "pilot": 200_000, "long": 2_000_000},
    }
    digest = _write(root / "manifest.json", manifest)
    for phase, condition, seed in sorted(expected_jobs(manifest)):
        job = root / "jobs" / phase / f"{condition}-{seed}"
        job.mkdir(parents=True)
        if phase == "rules":
            expert, student, probes = 0, 0, 0
        elif condition in ("uniform", "teacher_p"):
            expert, student, probes = 0, manifest["steps"][phase], 0
        else:
            expert, student, probes = 120_000, 0, 20_000
        suites = ("validation",) if phase == "pilot" else ("nominal", "shifted")
        draws = (0,) if phase == "rules" else manifest["action_seeds"]
        episodes = []
        for suite in suites:
            for pair_id in manifest["case_ids"][suite]:
                for seal in ("A", "B", "both"):
                    for draw in draws:
                        rescue = (seal == "B" and condition in ("scout_imitation", "faster_scout_imitation")) or (
                            seal == "A" and suite != "shifted" and condition == "faster_scout_imitation"
                            and (seed == 200 or pair_id == "pair-1")
                        )
                        episodes.append({
                            "suite": suite,
                            "pair_id": pair_id,
                            "seal": seal,
                            "action_seed": draw,
                            "env_seed": 1 if pair_id == "pair-1" else 2,
                            "seal_tick": 12,
                            "feasible": seal != "both",
                            "full_completion": rescue,
                            "mobile_safe": 3,
                            "mobile_dead": 0,
                            "patient_safe": rescue,
                            "return": 12.0,
                            "first_supported_infeasible": 18 if seal == "both" else None,
                            "any_unsupported_infeasible": False,
                            "ticks_charged": 32,
                            "kit_pickup_tick": 2 if rescue else None,
                            "treatment_positions_tick": 14 if rescue else None,
                            "treatment_start_tick": 15 if rescue else None,
                            "carry_tick": 16 if rescue else None,
                            "patient_shelter_tick": 29 if rescue else None,
                            "last_safe_carry_tick": 25 if rescue else None,
                            "safe_carry": rescue,
                        })
        data = {
            "seed": seed, "condition": condition, "phase": phase, "manifest_sha256": digest,
            "cost": {"expert_steps": expert, "student_steps": student, "probe_steps": probes,
                     "joint_steps": expert + student + probes},
            "episodes": episodes,
        }
        result_digest = _write(job / "result.json", data)
        _write(job / "receipt.json", {"sha256": {"result.json": result_digest}})
    return manifest


def test_final_checkpoint_package_still_verifies_the_final_weights(tmp_path):
    result = tmp_path / "result.json"
    policy = tmp_path / "runs" / "policy"
    policy.mkdir(parents=True)
    checkpoint = policy / "checkpoint.pt"
    checkpoint.write_bytes(b"final actor")
    periodic = policy / "checkpoint_000023130.pt"
    _write(tmp_path / "receipt.json", {"sha256": {
        "result.json": _write(result, {}),
        "runs/policy/checkpoint.pt": hashlib.sha256(b"final actor").hexdigest(),
        "runs/policy/checkpoint_000023130.pt": hashlib.sha256(b"intermediate actor").hexdigest(),
    }})
    with pytest.raises(FileNotFoundError):
        _verify_receipt(result)
    _verify_receipt(result, final_checkpoints_only=True)
    periodic.write_bytes(b"incorrect actor")
    with pytest.raises(ValueError, match="checkpoint_000023130"):
        _verify_receipt(result, final_checkpoints_only=True)
    periodic.write_bytes(b"intermediate actor")
    checkpoint.write_bytes(b"incorrect actor")
    with pytest.raises(ValueError, match="checkpoint.pt"):
        _verify_receipt(result, final_checkpoints_only=True)


def test_matched_intervals_and_improvement_gate(tmp_path):
    _study(tmp_path)
    report = build_report(tmp_path, samples=500)
    assert report["completed_jobs"] == report["expected_jobs"] == 29
    assert report["missing_jobs"] == []
    difference = report["paired_differences"]["nominal"]["faster_scout_imitation_minus_scout_imitation"]
    assert difference["seeds"] == [200, 201, 202]
    assert difference["metrics"]["gate_a_completion"]["mean"] == pytest.approx(2 / 3)
    assert difference["metrics"]["gate_a_completion"]["ci95"][0] > 0
    assert report["faster_scout_criterion"]["nominal"]["passes"]
    assert not report["faster_scout_criterion"]["shifted"]["passes"]
    assert report["t50_guardrail"]["nominal"]["scout_imitation"] == {
        "margin": -0.05, "passes": True, "lower_ci_clears_margin": True,
    }
    by_seed = report["results"]["confirmation"]["faster_scout_imitation"]["nominal"]["runs"][1]
    assert by_seed["gates"]["A"]["rates"]["safe_carry"] == 0.5
    assert by_seed["gates"]["A"]["safe_carry_given_carry"] == 1.0
    assert report["pilot_paired_differences"]["seeds"] == [100, 101, 102]


def test_partial_and_missing_job(tmp_path):
    _study(tmp_path)
    path = tmp_path / "jobs" / "confirmation" / "faster_scout_imitation-200" / "receipt.json"
    path.unlink()
    with pytest.raises(FileNotFoundError):
        build_report(tmp_path)
    result = build_report(tmp_path, allow_partial=True, samples=200)
    assert result["missing_jobs"] == [("confirmation", "faster_scout_imitation", 200)]
    assert result["t50_guardrail"]["nominal"]["faster_scout_imitation"]["passes"] is None
    assert not result["faster_scout_criterion"]["nominal"]["passes"]
    path.with_name("result.json").unlink()
    with pytest.raises(ValueError, match="Missing 1 jobs"):
        build_report(tmp_path)


def test_rejects_bad_hash_and_incomplete_pairs(tmp_path):
    _study(tmp_path)
    path = tmp_path / "jobs" / "confirmation" / "uniform-200" / "result.json"
    result = json.loads(path.read_text())
    result["episodes"].pop()
    digest = _write(path, result)
    with pytest.raises(ValueError, match="artifact does not match receipt"):
        build_report(tmp_path)
    _write(path.with_name("receipt.json"), {"sha256": {"result.json": digest}})
    with pytest.raises(ValueError, match="do not match the frozen cases and draws"):
        build_report(tmp_path)


def test_report_cli_exports_paper_artifacts(tmp_path):
    _study(tmp_path)
    output = tmp_path / "report"
    main([str(tmp_path), "--out", str(output), "--bootstrap-samples", "200", "--tables-only"])
    table = (output / "publication-results.md").read_text()
    assert "Nominal test suite" in table and "Shifted test suite" in table
    assert "Gate A gain of at least 15 points" in table and "Three-seed validation pilot" in table
    assert "Uniform MAPPO (2M)" in table


def test_report_cli_exports_figures(tmp_path):
    pytest.importorskip("matplotlib")
    _study(tmp_path)
    output = tmp_path / "report"
    main([str(tmp_path), "--out", str(output), "--bootstrap-samples", "200"])
    for name in ("rescue-salvage", "rescue-milestones"):
        assert (output / f"{name}.pdf").read_bytes().startswith(b"%PDF")
        assert (output / f"{name}.png").read_bytes().startswith(b"\x89PNG")
