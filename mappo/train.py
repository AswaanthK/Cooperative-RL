"""Recurrent MAPPO baseline on the 8x8 rescue task (uniform F/I mix).

Usage:
  python -m mappo.train --run-name baseline_s0 --seed 0 --total-steps 2e6
  python -m mappo.train --config configs/mappo_8x8.yaml --run-name smoke --iterations 5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from coop_rescue import NUM_ACTIONS, RescueParallelEnv
from curriculum.probes import run_probes
from curriculum.samplers import SAMPLERS
from curriculum.staged import TeacherRetainedFBC, TeacherStagedFBC, summarize_starts

from .model import Actor, Critic
from .rollout import NA, Batch, action_usage, collect, summarize


def compute_gae(b: Batch, gamma: float, lam: float, scale: float):
    T, B = b.rewards.shape
    adv = torch.zeros_like(b.values)
    last = torch.zeros(B, NA)
    r = b.rewards * scale
    for t in reversed(range(T)):
        nonterminal_next = b.valid[t + 1] if t + 1 < T else torch.zeros(B)
        v_next = b.values[t + 1] if t + 1 < T else torch.zeros(B, NA)
        delta = r[t, :, None] + gamma * v_next * nonterminal_next[:, None] - b.values[t]
        last = delta + gamma * lam * nonterminal_next[:, None] * last
        adv[t] = last * b.valid[t, :, None]
    return adv, adv + b.values


def file_sha256(stream) -> str:
    """SHA-256 of an open binary file (hashlib.file_digest needs Python 3.11+)."""
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def demonstration_loss(actor, demos, generator: torch.Generator, episodes: int) -> torch.Tensor:
    """Exp 2: cross-entropy to the scripted teacher's actions on a random batch of
    recorded demonstration episodes (the same loss the imitation actor was fit with,
    equal action weights plus 0.1 x evidence-status CE). The demonstrations are the
    teacher's own trajectories, recorded once before training; no new expert queries."""
    idx = torch.randint(demos.obs.shape[1], (episodes,), generator=generator)
    obs = demos.obs[:, idx].flatten(1, 2)
    mask = demos.mask[:, idx].flatten(1, 2)
    actions = demos.action[:, idx].flatten(1, 2)
    status = demos.status[:, idx].flatten(1, 2)
    active = demos.active[:, idx].flatten(1, 2)
    previous = torch.zeros((*obs.shape[:2], 4))
    previous[..., 0] = 1  # UNCERTAIN, as at the start of every episode
    hidden = actor.initial_state(obs.shape[1])
    with torch.no_grad():  # approximate the autoregressive status feature, as in imitation
        _, status_logits, _ = actor(obs, previous, mask, hidden)
        previous[1:] = status_logits[:-1].softmax(-1)
    logits, status_logits, _ = actor(obs, previous, mask, hidden)
    return F.cross_entropy(logits[active], actions[active]) + 0.1 * F.cross_entropy(status_logits[active], status[active])


def ppo_update(actor, critic, opt, b: Batch, cfg: dict, *, actor_frozen: bool = False,
               demos=None, demo_coef: float = 0.0, demo_generator: torch.Generator | None = None):
    """One PPO update. Exp 2 options (both off by default):
    - actor_frozen: critic warm-up; only the value loss is optimized, the actor is untouched.
    - demos/demo_coef: add demo_coef x demonstration_loss to every minibatch."""
    adv, ret = compute_gae(b, cfg["gamma"], cfg["gae_lambda"], cfg["reward_scale"])
    T, B = b.rewards.shape
    D = b.obs.shape[-1]
    pol_w = b.active * b.valid[..., None]  # policy loss only where the agent acted
    a_mean = (adv * pol_w).sum() / pol_w.sum().clamp(min=1)
    a_std = (((adv - a_mean) ** 2) * pol_w).sum() / pol_w.sum().clamp(min=1)
    adv_n = (adv - a_mean) / (a_std.sqrt() + 1e-8)
    aux_w = b.report_step if cfg["status_loss_on"] == "commander" else pol_w

    eye = torch.eye(NA)
    st_in = torch.cat([b.state[:, :, None].expand(T, B, NA, -1), eye.expand(T, B, NA, NA)], -1)
    stats = []
    for _ in range(cfg["ppo_epochs"]):
        perm = torch.randperm(B)
        for mb in perm.chunk(cfg["num_minibatches"]):
            n = len(mb) * NA
            if actor_frozen:
                # Critic warm-up: fit the value function to the starting policy's returns
                # without changing the policy (actor parameters get no gradient).
                v = critic(st_in[:, mb].reshape(T, n, -1))
                vw = b.valid[:, mb, None].expand(T, len(mb), NA).reshape(T, n)
                v_loss = (((v - ret[:, mb].reshape(T, n)) ** 2) * vw).sum() / vw.sum().clamp(min=1)
                opt.zero_grad()
                (cfg["value_coef"] * v_loss).backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg["max_grad_norm"])
                opt.step()
                stats.append(dict(pg_loss=0.0, v_loss=v_loss.item(), entropy=0.0, status_ce=0.0,
                                  approx_kl=0.0, demo_loss=0.0))
                continue
            obs = b.obs[:, mb].reshape(T, n, D)
            ps = b.prev_status[:, mb].reshape(T, n, 4)
            mk = b.mask[:, mb].reshape(T, n, NUM_ACTIONS)
            logits, status_logits, _ = actor(obs, ps, mk, actor.initial_state(n))
            dist = torch.distributions.Categorical(logits=logits)
            act = b.actions[:, mb].reshape(T, n)
            logp = dist.log_prob(act)
            w = pol_w[:, mb].reshape(T, n)
            denom = w.sum().clamp(min=1)
            ratio = torch.exp(logp - b.logp[:, mb].reshape(T, n))
            A = adv_n[:, mb].reshape(T, n)
            pg = -torch.min(ratio * A, ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * A)
            pg_loss = (pg * w).sum() / denom
            ent = (dist.entropy() * w).sum() / denom

            v = critic(st_in[:, mb].reshape(T, n, -1))
            vw = b.valid[:, mb, None].expand(T, len(mb), NA).reshape(T, n)
            v_loss = (((v - ret[:, mb].reshape(T, n)) ** 2) * vw).sum() / vw.sum().clamp(min=1)

            aw = aux_w[:, mb].reshape(T, n)
            ce = F.cross_entropy(status_logits.reshape(T * n, 4), b.status_target[:, mb].reshape(T * n), reduction="none")
            aux = (ce * aw.reshape(-1)).sum() / aw.sum().clamp(min=1)

            loss = pg_loss + cfg["value_coef"] * v_loss - cfg["entropy_coef"] * ent + cfg["status_coef"] * aux
            demo_loss = torch.zeros(())
            if demos is not None and demo_coef > 0:
                demo_loss = demonstration_loss(actor, demos, demo_generator, cfg["demonstrations"]["episodes_per_minibatch"])
                loss = loss + demo_coef * demo_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), cfg["max_grad_norm"])
            opt.step()
            with torch.no_grad():
                kl = (((ratio - 1) - torch.log(ratio)) * w).sum() / denom
            stats.append(dict(pg_loss=pg_loss.item(), v_loss=v_loss.item(), entropy=ent.item(), status_ce=aux.item(),
                              approx_kl=kl.item(), demo_loss=demo_loss.item()))
    return {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}


def demonstration_coef(demo_cfg: dict, steps_since_warmup: int) -> float:
    """Linear decay from coef_start to coef_end over decay_steps rollout steps after warm-up."""
    frac = min(1.0, max(0, steps_since_warmup) / max(1, int(demo_cfg["decay_steps"])))
    return float(demo_cfg["coef_start"] + (demo_cfg["coef_end"] - demo_cfg["coef_start"]) * frac)


def load_demonstrations(demo_cfg: dict):
    """Record the scripted teacher on the publication study's training worlds.

    These are the same worlds and teacher the starting imitation actor was fit on,
    so the demonstration loss adds no new expert data."""
    from baselines.faster_scout import FasterScoutRulePolicy
    from baselines.scout_rule import ScoutRulePolicy
    from eval.publication_worlds import suite_worlds
    from mappo.demonstration import record_demonstrations

    manifest = json.loads(Path(demo_cfg["manifest"]).read_text(encoding="utf-8"))
    worlds = list(suite_worlds(manifest["start_groups"], "training"))
    teacher = {"faster_scout": FasterScoutRulePolicy, "scout": ScoutRulePolicy}[demo_cfg["teacher"]]()
    return record_demonstrations(worlds, teacher)


def budget_reached(it: int, steps: int, cfg: dict) -> bool:
    """True once training should stop after iteration `it` with `steps` joint steps.

    If `total_joint_steps` is set it is the budget (the last iteration may
    overshoot by at most one rollout); otherwise `iterations` is.
    """
    total = cfg.get("total_joint_steps")
    if total is not None:
        return steps >= int(total)
    return it >= cfg["iterations"]


def load_initial_actor(actor: Actor, setup: dict) -> tuple[int, int]:
    """Initialize policy weights and preserve the provenance of their data."""
    path = Path(setup["checkpoint"])
    with path.open("rb") as stream:
        if file_sha256(stream) != setup["sha256"]:
            raise ValueError("initial actor checkpoint does not match its planned hash")
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
    costs = setup["expert_steps"], setup["validation_steps"]
    if any(type(cost) is not int or cost < 0 for cost in costs):
        raise ValueError("initial actor costs must be nonnegative integer steps")
    if checkpoint["cfg"].get("demonstration_steps") != costs[0]:
        raise ValueError("expert steps differ from the initial actor checkpoint")
    actor.load_state_dict(checkpoint["actor"])
    return costs


def save_checkpoint(
    run: Path, actor, critic, opt, cfg: dict, it: int, steps: int, *,
    filename: str | None = None, sampler_state: dict | None = None,
) -> Path:
    """T18: keep every periodic checkpoint as checkpoint_<steps>.pt (for learning-
    progress and failure analysis) and mirror the latest to checkpoint.pt, which
    eval.run and MappoPolicy.from_checkpoint load by default."""
    state = {"actor": actor.state_dict(), "critic": critic.state_dict(), "optimizer": opt.state_dict(),
             "cfg": cfg, "iter": it, "joint_steps": steps}
    if sampler_state is not None:
        state["sampler_state"] = sampler_state
    if filename is not None:
        path = run / filename
        temporary = path.with_name(path.name + ".tmp")
        torch.save(state, temporary)
        temporary.replace(path)
        return path
    path = run / f"checkpoint_{steps:09d}.pt"
    torch.save(state, path)
    torch.save(state, run / "checkpoint.pt")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mappo_8x8.yaml")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--iterations", type=int, default=None,
                    help="iteration budget; ignored when a joint-step budget is set")
    ap.add_argument("--total-steps", type=float, default=None,
                    help="joint-step budget, e.g. 2e6; overrides --iterations")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--sampler", choices=tuple(SAMPLERS),
                    help="training scenario sampler (default: uniform, unless set in config)")
    ap.add_argument("--threads", type=int, default=None,
                    help="torch intra-op threads (T03: ~4 is fastest on laptops; default = torch default)")
    args = ap.parse_args(argv)
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    cfg = yaml.safe_load(open(args.config))
    if args.iterations is not None:
        cfg["iterations"] = args.iterations
        if args.total_steps is None:
            cfg["total_joint_steps"] = None  # an explicit --iterations wins over the config's step budget
    if args.total_steps is not None:
        cfg["total_joint_steps"] = int(args.total_steps)
    if args.seed is not None:
        cfg["seed"] = args.seed
    name = args.sampler if args.sampler is not None else cfg.get("sampler", "uniform")
    if not isinstance(name, str) or name not in SAMPLERS:
        ap.error(f"unknown sampler {name!r}; choose from {', '.join(SAMPLERS)}")
    sampler_options = cfg.get("sampler_options", {})
    if not isinstance(sampler_options, dict) or not isinstance(sampler_options.get(name, {}), dict):
        ap.error("sampler_options must map sampler names to option mappings")
    sampler = SAMPLERS[name](cfg["scenarios"], **sampler_options.get(name, {}))
    sample_start = getattr(sampler, "sample_start", sampler.sample)
    cfg["sampler"] = name
    run = Path("runs") / (args.run_name or time.strftime("mappo-%Y%m%d-%H%M%S"))
    run.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(run / "config.yaml", "w"))

    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    probe = RescueParallelEnv()
    probe.reset()
    actor = Actor(probe.obs_dim, NUM_ACTIONS)
    critic = Critic(probe.state().shape[0])
    initialization = cfg.get("actor_initialization")
    expert_steps = initial_validation_steps = initialization_charge = 0
    if initialization is not None:
        try:
            expert_steps, initial_validation_steps = load_initial_actor(actor, initialization)
            if initialization.get("charge_to_budget", True):
                initialization_charge = expert_steps + initial_validation_steps
            if cfg.get("total_joint_steps") is not None and initialization_charge >= cfg["total_joint_steps"]:
                raise ValueError("the budget must leave room for student rollouts after initialization")
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
            ap.error(f"cannot initialize actor: {error}")
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=cfg["lr"], eps=1e-5)
    # Exp 2 (both off unless configured): critic warm-up and a decaying demonstration loss.
    critic_warmup_steps = int(cfg.get("critic_warmup_steps", 0))
    demos = demo_generator = None
    demo_cfg = cfg.get("demonstrations")
    if demo_cfg is not None:
        demos = load_demonstrations(demo_cfg)
        demo_generator = torch.Generator().manual_seed(int(cfg["seed"]))
        print(f"recorded {demos.obs.shape[1]} demonstration episodes ({demos.joint_steps} joint steps)", flush=True)
    steps = initialization_charge
    rollout_steps = 0
    # Adaptive samplers carry fixed probe episodes. Probing costs joint steps,
    # which are charged to the budget, and never updates the student.
    has_probes = bool(getattr(sampler, "probes", None))
    probe_every = int(cfg.get("probe_every", 50_000))
    next_probe, probe_steps = steps + probe_every, 0
    log = open(run / "metrics.jsonl", "a")
    it = 0
    done = False
    while not done:
        it += 1
        t0 = time.time()
        scenarios = [sample_start(rng) for _ in range(cfg["episodes_per_iter"])]
        batch = collect(actor, critic, scenarios, seed=int(rng.integers(1 << 30)))
        collected_steps = int(batch.valid.sum().item())
        rollout_steps += collected_steps
        steps += collected_steps
        t1 = time.time()
        actor_frozen = rollout_steps <= critic_warmup_steps
        demo_coef = demonstration_coef(demo_cfg, rollout_steps - critic_warmup_steps) if demos is not None else 0.0
        upd = ppo_update(actor, critic, opt, batch, cfg, actor_frozen=actor_frozen,
                         demos=demos, demo_coef=demo_coef, demo_generator=demo_generator)
        if critic_warmup_steps or demos is not None:
            upd.update(actor_frozen=actor_frozen, demo_coef=demo_coef)
        teacher = {}
        probe_details = {}
        checkpoint_saved = checkpoint_restored = False
        if has_probes:
            if steps >= next_probe:
                probe_options = {"context_rng": True} if cfg.get("probe_context_rng", False) else {}
                result = run_probes(actor, critic, sampler.probes, seed=cfg["seed"], **probe_options)
                probe_details = {"probe_milestones": [
                    {"bin": repr(summary["bin"]), "episodes": summary.get("episodes"),
                     "milestones": summary.get("milestones", {})} for summary in result.summaries
                ]}
                sampler.update(result.summaries)
                steps += result.joint_steps
                probe_steps += result.joint_steps
                next_probe += probe_every
                if isinstance(sampler, TeacherRetainedFBC):
                    if sampler.checkpoint_action == "save":
                        save_checkpoint(run, actor, critic, opt, cfg, it, steps,
                                        filename="best_checkpoint.pt", sampler_state=sampler.state())
                        checkpoint_saved = True
                    elif sampler.checkpoint_action == "restore":
                        best = torch.load(run / "best_checkpoint.pt", map_location="cpu", weights_only=False)
                        actor.load_state_dict(best["actor"])
                        critic.load_state_dict(best["critic"])
                        opt.load_state_dict(best["optimizer"])
                        checkpoint_restored = True
            teacher = {"probe_steps": probe_steps, **sampler.state()}
        row = {"iter": it, "joint_steps": steps, **summarize(batch.summaries), **action_usage(batch), **upd, **teacher, **probe_details,
               "collect_s": round(t1 - t0, 2), "update_s": round(time.time() - t1, 2)}
        if initialization is not None:
            row.update(rollout_steps=rollout_steps, expert_steps=expert_steps,
                       initial_validation_steps=initial_validation_steps, initialization_charge=initialization_charge)
        if isinstance(sampler, TeacherStagedFBC):
            row["by_start_stage"] = summarize_starts(scenarios, batch.summaries, batch.milestones)
        if isinstance(sampler, TeacherRetainedFBC):
            row.update(checkpoint_saved=checkpoint_saved, checkpoint_restored=checkpoint_restored)
        log.write(json.dumps(row) + "\n")
        log.flush()
        done = budget_reached(it, steps, cfg)
        if it % cfg["print_every"] == 0 or it == 1 or done:
            print(f"it {it:5d} steps {steps:8d} ret {row['return']:7.2f} | F-complete {row['feasible_completion']:.2f} "
                  f"I-salvage {row['infeasible_salvage']:.2f} deaths {row['mobile_deaths']:.2f} "
                  f"unsup-INF {row['unsupported_infeasible']:.2f} diag-recall {row['diagnosis_recall_I']:.2f} "
                  f"ent {row['entropy']:.2f} ({row['collect_s']}s+{row['update_s']}s)", flush=True)
        if it % cfg["save_every"] == 0 or done:
            state = sampler.state() if isinstance(sampler, TeacherStagedFBC) else None
            save_checkpoint(run, actor, critic, opt, cfg, it, steps, sampler_state=state)
    log.close()
    print(f"done: {run} ({it} iterations, {steps} joint steps)")
    return run


if __name__ == "__main__":
    main()
