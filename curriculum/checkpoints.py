"""Training starts from successful scripted rescues (T44).

Replay a reference plan with `checkpoints_from_fixture("A")` or supply a
scripted witness for a training scenario with `checkpoints_from_policy`.
Each result restores the full simulator state at its original decision tick.
Use normal episode reset for evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from coop_rescue import RescueParallelEnv, ScenarioConfig
from coop_rescue.env import TREATMENT_TICKS, EnvSnapshot
from coop_rescue.scripted import run_fixture
from eval.policy import Policy, run_episode

Stage = str  # Includes named milestones and numbered decisions before treatment.


class UnsuccessfulRescue(ValueError):
    """The scripted witness did not shelter the full team and patient."""


@dataclass(frozen=True)
class CheckpointStart:
    """One training start with provenance for curriculum sampling."""

    scenario: ScenarioConfig
    seed: int
    tick: int
    stage: Stage
    snapshot: EnvSnapshot = field(repr=False)

    def restore(self, env: RescueParallelEnv):
        """Restore this start and return the environment's observations and infos."""
        return env.restore(self.snapshot)


@dataclass(frozen=True)
class _Frame:
    tick: int
    kit_present: bool
    carrying: bool
    snapshot: EnvSnapshot


def _frame(env: RescueParallelEnv) -> _Frame:
    return _Frame(env.t, env.kit_pos is not None, env.patient_state == "carried", env.snapshot())


def _starts(
    frames: list[_Frame], finished: RescueParallelEnv, seed: int, *,
    include_treatment_finish: bool = False, include_intermediate: bool = False,
) -> tuple[CheckpointStart, ...]:
    scenario = finished.cfg
    if not finished.timing_bound_ok:
        raise ValueError(f"{scenario.name}: seal tick must precede the earliest patient exit")
    if not finished.episode_summary()["full_completion"]:
        raise UnsuccessfulRescue(f"{scenario.name}: checkpoint starts require a successful full rescue")

    pickup = next((before for before, after in zip(frames, frames[1:])
                   if before.kit_present and not after.kit_present), None)
    carry = next((frame for frame in frames if frame.carrying), None)
    if pickup is None or carry is None:
        raise ValueError(f"{scenario.name}: rescue did not record the pickup and carry transitions")
    # Completing treatment requires consecutive steps. Trace back from the
    # start of carry to the successful attempt, even after interrupted attempts.
    by_tick = {frame.tick: frame for frame in frames}
    treatment = by_tick[carry.tick - TREATMENT_TICKS]
    starts = [CheckpointStart(scenario, seed, pickup.tick, "kit_pickup", pickup.snapshot)]
    if include_intermediate:
        for stage, tick in (
            ("kit_departure", pickup.tick + 1),
            ("patient_approach_far", max(pickup.tick + 1, treatment.tick - 4)),
            ("patient_approach_near", max(pickup.tick + 1, treatment.tick - 2)),
        ):
            frame = by_tick[tick]
            starts.append(CheckpointStart(scenario, seed, tick, stage, frame.snapshot))
    starts.append(CheckpointStart(scenario, seed, treatment.tick, "joint_treatment", treatment.snapshot))
    if include_intermediate:
        frame = by_tick[carry.tick - 2]
        starts.append(CheckpointStart(scenario, seed, frame.tick, "treatment_two_remaining", frame.snapshot))
    if include_treatment_finish or include_intermediate:
        final_decision = by_tick[carry.tick - 1]
        starts.append(CheckpointStart(scenario, seed, final_decision.tick, "treatment_finish", final_decision.snapshot))
    starts.append(CheckpointStart(scenario, seed, carry.tick, "patient_carry", carry.snapshot))
    return tuple(starts)


def checkpoints_from_fixture(
    name: str, seed: int = 0, *, include_intermediate: bool = False,
) -> tuple[CheckpointStart, ...]:
    """Use a successful hand-scripted reference fixture, such as A or C-F."""
    frames: list[_Frame] = []

    def capture(env: RescueParallelEnv) -> None:
        frames.append(_frame(env))

    finished = run_fixture(name, seed=seed, on_tick=capture)
    return _starts(frames, finished, seed, include_intermediate=include_intermediate)


class _RecordingPolicy(Policy):
    def __init__(self, policy: Policy):
        self.policy = policy
        self.frames: list[_Frame] = []

    def reset(self, env):
        self.policy.reset(env)

    def act(self, env, obs):
        self.frames.append(_frame(env))
        return self.policy.act(env, obs)

    def final_report(self, env, obs):
        return self.policy.final_report(env, obs)


def checkpoints_from_policy(
    policy: Policy, scenario: ScenarioConfig, seed: int, *,
    include_treatment_finish: bool = False, include_intermediate: bool = False,
) -> tuple[CheckpointStart, ...]:
    """Use a scripted rescue witness, such as AlwaysRescuePolicy, on a training world."""
    recorder = _RecordingPolicy(policy)
    finished = run_episode(recorder, scenario, seed)
    return _starts(recorder.frames, finished, seed, include_treatment_finish=include_treatment_finish,
                   include_intermediate=include_intermediate)


def decision_path_from_policy(policy: Policy, scenario: ScenarioConfig, seed: int) -> dict[str, CheckpointStart]:
    """Return treatment milestones and every earlier witnessed decision state."""
    recorder = _RecordingPolicy(policy)
    finished = run_episode(recorder, scenario, seed)
    starts = _starts(recorder.frames, finished, seed, include_treatment_finish=True)
    path = {start.stage: start for start in starts if start.stage in (
        "joint_treatment", "treatment_two_remaining", "treatment_finish",
    )}
    treatment_tick = path["joint_treatment"].tick
    frames = {frame.tick: frame for frame in recorder.frames}
    two_remaining = frames[treatment_tick + 1]
    path["treatment_two_remaining"] = CheckpointStart(
        scenario, seed, two_remaining.tick, "treatment_two_remaining", two_remaining.snapshot,
    )
    for tick in range(treatment_tick):
        stage = f"before_treatment_{treatment_tick - tick}"
        path[stage] = CheckpointStart(scenario, seed, tick, stage, frames[tick].snapshot)
    path["tick_zero"] = CheckpointStart(scenario, seed, 0, "tick_zero", frames[0].snapshot)
    return path
