"""Batched episode collection for MAPPO.

The recurrent actor starts with zero hidden state at reset or at a curriculum
checkpoint. A checkpoint retains the simulator clock for the remaining steps.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List

import numpy as np
import torch

from coop_rescue import ACTION_NAMES, AGENT_IDS, NUM_ACTIONS, STATUSES, RescueParallelEnv, ScenarioConfig
from coop_rescue.env import REPORT_EVERY, TREATMENT_TICKS, _adjacent

if TYPE_CHECKING:
    from curriculum.checkpoints import CheckpointStart

NA = len(AGENT_IDS)


@dataclass
class Batch:
    obs: torch.Tensor  # [T,B,NA,D]
    prev_status: torch.Tensor  # [T,B,NA,4]
    mask: torch.Tensor  # [T,B,NA,A] bool
    state: torch.Tensor  # [T,B,S]
    actions: torch.Tensor  # [T,B,NA]
    logp: torch.Tensor  # [T,B,NA]
    values: torch.Tensor  # [T,B,NA]
    rewards: torch.Tensor  # [T,B]
    valid: torch.Tensor  # [T,B] env still running at this step
    active: torch.Tensor  # [T,B,NA] agent acting (alive & not sheltered)
    status_target: torch.Tensor  # [T,B,NA] long
    report_step: torch.Tensor  # [T,B,NA] commander report tick
    summaries: List[dict]
    milestones: List[dict] | None = None
    # Optional online coach (DAgger-style): the scripted teacher's action in the
    # state the *student* reached, and whether that label is usable (legal, acting).
    coach_actions: torch.Tensor | None = None  # [T,B,NA] long
    coach_valid: torch.Tensor | None = None  # [T,B,NA] float


def make_report(env: RescueParallelEnv, status_idx: int) -> dict:
    status = STATUSES[status_idx]
    # MVP auto-citation: cite the commander's own minimal certificate for the
    # chosen status (stand-in for the learned pointer head). An INFEASIBLE claim
    # without both seal tokens is therefore still unsupported.
    ids = env.certificate_ids(env.commander, status)
    goal = "EVACUATE" if status in ("INFEASIBLE", "COMPLETE") else "RESCUE"
    return {"status": status, "evidence_ids": ids, "next_goal": goal}


def treatment_positioned(env: RescueParallelEnv) -> bool:
    """Whether two active agents, including a kit holder, can treat now."""
    adjacent = [state for state in env.st.values() if state.active and _adjacent(state.pos, env.patient_pos)]
    return (env.patient_state == "waiting" and len({state.pos for state in adjacent}) >= 2
            and any(state.has_kit for state in adjacent))


@torch.no_grad()
def collect(
    actor,
    critic,
    scenarios: Sequence[ScenarioConfig | CheckpointStart],
    seed: int,
    greedy: bool = False,
    device: str = "cpu",
    coach_factory=None,
) -> Batch:
    """Roll out B episodes. With coach_factory (a zero-argument callable returning a
    rule Policy), one coach per episode observes the student's own trajectory and
    records what it would do at every step; its actions are never executed."""
    B = len(scenarios)
    envs = [RescueParallelEnv() for _ in range(B)]
    obs_list = []
    prefix = {}
    milestones = [{"kit_pickup": False, "treatment_started": False,
                   "treatment_completed": False, "patient_sheltered": False,
                   "treatment_positioned": False, "initial_treatment_positioned": False} for _ in scenarios]
    for i, (env, start) in enumerate(zip(envs, scenarios)):
        if isinstance(start, ScenarioConfig):
            obs, _ = env.reset(seed=seed + i, options={"scenario": start})
        else:
            obs, _ = start.restore(env)
            prefix[i] = (env.ep_return, env.ticks_charged, env.n_packets)
        obs_list.append(obs)
        milestones[i]["initial_treatment_positioned"] = treatment_positioned(env)
    T = max(env.cfg.horizon - env.t for env in envs)
    D = envs[0].obs_dim
    Sd = envs[0].state().shape[0]

    buf = {
        "obs": np.zeros((T, B, NA, D), np.float32),
        "prev_status": np.zeros((T, B, NA, 4), np.float32),
        "mask": np.zeros((T, B, NA, NUM_ACTIONS), bool),
        "state": np.zeros((T, B, Sd), np.float32),
        "actions": np.zeros((T, B, NA), np.int64),
        "logp": np.zeros((T, B, NA), np.float32),
        "values": np.zeros((T, B, NA), np.float32),
        "rewards": np.zeros((T, B), np.float32),
        "valid": np.zeros((T, B), np.float32),
        "active": np.zeros((T, B, NA), np.float32),
        "status_target": np.zeros((T, B, NA), np.int64),
        "report_step": np.zeros((T, B, NA), np.float32),
    }
    buf["mask"][..., 0] = True  # padded steps: keep a valid (arbitrary) action
    coaches = None
    if coach_factory is not None:
        coaches = [coach_factory() for _ in range(B)]
        for coach, env in zip(coaches, envs):
            coach.reset(env)
        buf["coach_actions"] = np.zeros((T, B, NA), np.int64)
        buf["coach_valid"] = np.zeros((T, B, NA), np.float32)
    h = actor.initial_state(B * NA, device)
    prev_status = np.zeros((B, NA, 4), np.float32)
    prev_status[..., 0] = 1.0  # start as UNCERTAIN
    eye = np.eye(NA, dtype=np.float32)

    for t in range(T):
        running = [not e.done for e in envs]
        if not any(running):
            break
        for b, e in enumerate(envs):
            if not running[b]:
                continue
            o = obs_list[b]
            for i, a in enumerate(AGENT_IDS):
                buf["obs"][t, b, i] = o[a]["obs"]
                buf["mask"][t, b, i] = o[a]["action_mask"]
                buf["active"][t, b, i] = float(e.st[a].active)
                buf["status_target"][t, b, i] = STATUSES.index(e.evidence_target(a))
                buf["report_step"][t, b, i] = float(a == e.commander and e.st[a].active and e.t % REPORT_EVERY == 0)
            buf["state"][t, b] = e.state()
            buf["valid"][t, b] = 1.0
            if coaches is not None:
                # The coach sees exactly what the actors see (rule policies read only
                # obs, own accessible memory and public map facts) and keeps its own
                # internal plan state; its labels supervise, they are never executed.
                labels, _ = coaches[b].act(e, o)
                for i, a in enumerate(AGENT_IDS):
                    label = int(labels.get(a, 0))
                    buf["coach_actions"][t, b, i] = label
                    buf["coach_valid"][t, b, i] = float(e.st[a].active and bool(o[a]["action_mask"][label]))
        buf["prev_status"][t] = prev_status

        obs_t = torch.as_tensor(buf["obs"][t].reshape(1, B * NA, D), device=device)
        ps_t = torch.as_tensor(prev_status.reshape(1, B * NA, 4), device=device)
        mk_t = torch.as_tensor(buf["mask"][t].reshape(1, B * NA, -1), device=device)
        logits, status_logits, h = actor(obs_t, ps_t, mk_t, h)
        dist = torch.distributions.Categorical(logits=logits[0])
        act = logits[0].argmax(-1) if greedy else dist.sample()
        buf["actions"][t] = act.view(B, NA).cpu().numpy()
        buf["logp"][t] = dist.log_prob(act).view(B, NA).cpu().numpy()
        st_in = np.concatenate([np.repeat(buf["state"][t][:, None], NA, 1), np.broadcast_to(eye, (B, NA, NA))], -1)
        buf["values"][t] = critic(torch.as_tensor(st_in, device=device)).cpu().numpy()
        probs = torch.softmax(status_logits[0], -1).view(B, NA, 4).cpu().numpy()
        prev_status = probs  # detached feature for the next tick

        for b, e in enumerate(envs):
            if not running[b]:
                continue
            acts = {a: int(buf["actions"][t, b, i]) for i, a in enumerate(AGENT_IDS)}
            ci = AGENT_IDS.index(e.commander)
            rep = make_report(e, int(probs[b, ci].argmax())) if e.t % REPORT_EVERY == 0 else None
            kit_present, treatment, patient_state = e.kit_pos is not None, e.treatment, e.patient_state
            positioned = treatment_positioned(e)
            obs_list[b], rew, *_ = e.step(acts, report=rep)
            milestones[b]["kit_pickup"] |= kit_present and e.kit_pos is None
            milestones[b]["treatment_started"] |= treatment == 0 < e.treatment
            milestones[b]["treatment_completed"] |= treatment < TREATMENT_TICKS <= e.treatment
            milestones[b]["patient_sheltered"] |= patient_state != "sheltered" and e.patient_state == "sheltered"
            milestones[b]["treatment_positioned"] |= not positioned and treatment_positioned(e)
            buf["rewards"][t, b] = rew[AGENT_IDS[0]]
            if e.done:
                ci_alive = e.st[e.commander].alive
                if ci_alive:  # final report after terminal receipt delivery
                    o_c = obs_list[b][e.commander]
                    x = torch.as_tensor(o_c["obs"][None, None], device=device)
                    p = torch.as_tensor(probs[b, ci][None, None], device=device)
                    m = torch.as_tensor(o_c["action_mask"][None, None], device=device)
                    hc = h[:, b * NA + ci: b * NA + ci + 1]
                    _, sl, _ = actor(x, p, m, hc)
                    e.final_report(make_report(e, int(sl[0, 0].argmax())))

    summaries = [env.episode_summary() for env in envs]
    for i, (reward, ticks, packets) in prefix.items():
        # Reward and cost come from the student's steps. The outcome labels
        # and evidence timestamps still describe the episode on its true clock.
        summaries[i]["return"] -= reward
        summaries[i]["ticks_charged"] -= ticks
        summaries[i]["packets"] -= packets

    t_dev = lambda k, dt=None: torch.as_tensor(buf[k], device=device) if dt is None else torch.as_tensor(buf[k], device=device, dtype=dt)
    return Batch(
        obs=t_dev("obs"), prev_status=t_dev("prev_status"), mask=t_dev("mask"), state=t_dev("state"),
        actions=t_dev("actions"), logp=t_dev("logp"), values=t_dev("values"), rewards=t_dev("rewards"),
        valid=t_dev("valid"), active=t_dev("active"), status_target=t_dev("status_target"),
        report_step=t_dev("report_step"), summaries=summaries, milestones=milestones,
        coach_actions=t_dev("coach_actions") if coaches is not None else None,
        coach_valid=t_dev("coach_valid") if coaches is not None else None,
    )


def action_usage(batch: "Batch") -> Dict[str, float]:
    """T21: fraction of each action among steps where an agent was acting
    (alive, not sheltered, episode running). Keys: act_N ... act_INTENT; they
    sum to 1. A quick signal for whether agents ever PICKUP, RESCUE or SHARE."""
    w = (batch.active * batch.valid[..., None]).flatten()
    acts = batch.actions.flatten()
    counts = torch.bincount(acts[w > 0], minlength=NUM_ACTIONS).double()
    total = counts.sum().item()
    return {f"act_{name}": (counts[i].item() / total if total else float("nan"))
            for i, name in enumerate(ACTION_NAMES)}


def summarize(summaries: List[dict]) -> Dict[str, float]:
    """Proposal-style metrics, split by physical feasibility."""
    F = [s for s in summaries if s["feasible"]]
    I = [s for s in summaries if not s["feasible"]]
    mean = lambda xs: float(np.mean(xs)) if xs else float("nan")
    out = {
        "return": mean([s["return"] for s in summaries]),
        "feasible_completion": mean([s["full_completion"] for s in F]),
        "feasible_mobile_safe": mean([s["mobile_safe"] / 3 for s in F]),
        "infeasible_salvage": mean([s["mobile_safe"] / 3 for s in I]),  # primary outcome (planner max = 3)
        "mobile_deaths": mean([s["mobile_dead"] for s in summaries]),
        "unsupported_infeasible": mean([s["any_unsupported_infeasible"] for s in summaries]),
        "false_infeasible_on_F": mean([s["any_false_infeasible"] for s in F]),
        "false_complete": mean([s["any_false_complete"] for s in summaries]),
        "diagnosis_recall_I": mean([s["first_supported_infeasible"] is not None for s in I]),
        "commander_cert_I": mean([s["first_commander_cert"] is not None for s in I]),
        "union_cert_I": mean([s["first_union_cert"] is not None for s in I]),
        "packets": mean([s["packets"] for s in summaries]),
        "episode_ticks": mean([s["ticks_charged"] for s in summaries]),
    }
    return out
