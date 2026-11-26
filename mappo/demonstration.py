"""Fit the recurrent rescue policy to scout demonstrations on training layouts."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
import random
from dataclasses import dataclass, replace
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from baselines.scout_rule import ScoutRulePolicy
from coop_rescue import AGENT_IDS, NUM_ACTIONS, STATUSES, RescueParallelEnv, ScenarioConfig
from coop_rescue.config import start_cells
from coop_rescue.env import INTENT, RESCUE, WAIT
from eval.policy import MappoPolicy, Policy
from eval.run import evaluate
from eval.worlds import EvalWorld, load_suite
from mappo.model import Actor

LAYOUT_SEED = 20261122
VALIDATION_LAYOUTS = 18
SEAL_SETS = (("A",), ("B",), ("A", "B"))


def split_worlds() -> tuple[list[EvalWorld], list[EvalWorld]]:
    """Split ordered starts before collecting actions or evaluating a policy."""
    base = ScenarioConfig(fire_interval=6)
    frozen = {world.scenario.agent_starts for world in load_suite("hard")}
    layouts = [starts for starts in permutations(start_cells(base, hide_gates=True), len(AGENT_IDS))
               if starts not in frozen]
    random.Random(LAYOUT_SEED).shuffle(layouts)
    validation_layouts = layouts[:VALIDATION_LAYOUTS]
    training_layouts = layouts[VALIDATION_LAYOUTS:]

    def worlds(layouts, *, validation: bool):
        result = []
        for index, starts in enumerate(layouts):
            for seal_tick in (12, 16):
                commanders = (index % len(AGENT_IDS),) if validation else range(len(AGENT_IDS))
                for commander in commanders:
                    for seals in SEAL_SETS:
                        feasible = len(seals) == 1
                        stratum = "F" if feasible else "I"
                        scenario = replace(
                            base, name=f"demo-{stratum}-{'-'.join(seals)}", stratum=stratum, seals=seals,
                            agent_starts=starts, commander=commander, seal_tick=seal_tick,
                            pair_id=f"demo-{index}-{seal_tick}-{commander}",
                        )
                        seed = (82_000 if validation else 72_000) + 6 * index + 3 * (seal_tick == 16) + commander
                        result.append(EvalWorld(scenario, seed))
        return result

    return worlds(training_layouts, validation=False), worlds(validation_layouts, validation=True)


@dataclass
class Demonstrations:
    obs: torch.Tensor
    mask: torch.Tensor
    action: torch.Tensor
    status: torch.Tensor
    active: torch.Tensor
    joint_steps: int


def record_demonstrations(
    worlds: Sequence[EvalWorld], teacher: Policy | None = None, *,
    context: Callable[[ScenarioConfig], np.ndarray] | None = None,
) -> Demonstrations:
    """Store only actor observations, action masks, and supervision targets."""
    env = RescueParallelEnv()
    env.reset()
    shape = (max(world.scenario.horizon for world in worlds), len(worlds), len(AGENT_IDS))
    context_size = context(env.cfg).size if context is not None else 0
    observations = np.zeros((*shape, env.obs_dim + context_size), dtype=np.float32)
    masks = np.zeros((*shape, NUM_ACTIONS), dtype=bool)
    masks[..., WAIT] = True
    actions = np.full(shape, WAIT, dtype=np.int64)
    status = np.zeros(shape, dtype=np.int64)
    active = np.zeros(shape, dtype=bool)
    steps = 0
    if teacher is None:
        teacher = ScoutRulePolicy()
    for job, world in enumerate(worlds):
        obs, _ = env.reset(seed=world.seed, options={"scenario": world.scenario})
        extra = context(world.scenario) if context is not None else ()
        teacher.reset(env)
        while not env.done:
            tick = env.t
            labels, report = teacher.act(env, obs)
            for index, agent in enumerate(AGENT_IDS):
                observation = obs[agent]
                action = labels[agent]
                mask = observation["action_mask"]
                if not mask[action]:
                    raise ValueError(f"scout chose an illegal action for {agent} at tick {tick}")
                observations[tick, job, index, :env.obs_dim] = observation["obs"]
                observations[tick, job, index, env.obs_dim:] = extra
                masks[tick, job, index] = mask
                actions[tick, job, index] = action
                status[tick, job, index] = STATUSES.index(env.evidence_target(agent))
                active[tick, job, index] = mask[INTENT]
            obs, *_ = env.step(labels, report=report)
        steps += env.t
    return Demonstrations(*(torch.from_numpy(array) for array in (observations, masks, actions, status, active)), steps)


def fit_epoch(actor: Actor, optimizer, demonstrations: Demonstrations, *, batch_size: int,
              rescue_weight: float, generator: torch.Generator) -> float:
    episodes = torch.randperm(demonstrations.obs.shape[1], generator=generator)
    losses = []
    for indices in episodes.split(batch_size):
        obs = demonstrations.obs[:, indices].flatten(1, 2)
        mask = demonstrations.mask[:, indices].flatten(1, 2)
        actions = demonstrations.action[:, indices].flatten(1, 2)
        status = demonstrations.status[:, indices].flatten(1, 2)
        active = demonstrations.active[:, indices].flatten(1, 2)

        previous = torch.zeros((*obs.shape[:2], len(STATUSES)))
        previous[..., STATUSES.index("UNCERTAIN")] = 1
        hidden = actor.initial_state(obs.shape[1])
        # Approximate the autoregressive status feature with one pass over the
        # same observations. Status labels are used only for the loss.
        with torch.no_grad():
            _, logits, _ = actor(obs, previous, mask, hidden)
            previous[1:] = logits[:-1].softmax(-1)
        logits, status_logits, _ = actor(obs, previous, mask, hidden)
        weights = torch.where(actions[active] == RESCUE, rescue_weight, 1.0)
        ce = F.cross_entropy(logits[active], actions[active], reduction="none")
        loss = (ce * weights).sum() / weights.sum().clamp(min=1)
        loss = loss + 0.1 * F.cross_entropy(status_logits[active], status[active])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def validation_rank(metrics: dict) -> tuple[bool, float, float]:
    salvage = metrics["infeasible_salvage"]
    if salvage >= 0.95:
        return True, metrics["feasible_completion"], salvage
    return False, salvage, metrics["feasible_completion"]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, help="Training seed")
    parser.add_argument("--out", type=Path, required=True, help="New run directory")
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--validate-every", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--rescue-weight", type=float, default=4.0,
                        help="Use zero to remove direct RESCUE action supervision")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--study-manifest", type=Path,
                        help="use the publication splits and export the fixed final epoch")
    parser.add_argument("--varied-layouts", action="store_true",
                        help="rotate the publication training worlds through four kit and patient placements")
    parser.add_argument("--teacher", choices=("scout", "faster_scout"), default="scout")
    args = parser.parse_args(argv)
    if min(args.epochs, args.validate_every, args.batch_size, args.threads) < 1:
        parser.error("epochs, validation interval, batch size, and threads must be positive")
    if not np.isfinite([args.lr, args.rescue_weight]).all() or args.lr <= 0 or args.rescue_weight < 0:
        parser.error("learning rate must be positive and rescue weight must be nonnegative and finite")
    if args.varied_layouts and not args.study_manifest:
        parser.error("--varied-layouts requires --study-manifest")

    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    if args.study_manifest:
        from eval.publication_worlds import fingerprint, start_groups, suite_worlds

        manifest = json.loads(args.study_manifest.read_text(encoding="utf-8"))
        groups = manifest["start_groups"]
        if groups != start_groups():
            raise ValueError("study start groups differ from the frozen split")
        train_worlds = list(suite_worlds(groups, "training"))
        validation_worlds = list(suite_worlds(groups, "validation"))
        for suite, worlds in (("training", train_worlds), ("validation", validation_worlds)):
            if fingerprint(tuple(worlds)) != manifest["worlds_sha256"][suite]:
                raise ValueError(f"{suite} world fingerprint differs from the study manifest")
        if args.varied_layouts:
            from eval.rescue_followup import TRAIN_LAYOUTS, training_worlds

            train_worlds = list(training_worlds(varied=True))
        if manifest["smoke"]:
            train_worlds = train_worlds[:12]
            validation_worlds = validation_worlds[:6]
    else:
        train_worlds, validation_worlds = split_worlds()
    if args.teacher == "faster_scout":
        from baselines.faster_scout import FasterScoutRulePolicy

        teacher = FasterScoutRulePolicy()
    else:
        teacher = ScoutRulePolicy()
    demonstrations = record_demonstrations(train_worlds, teacher)
    actor = Actor(demonstrations.obs.shape[-1], NUM_ACTIONS)
    policy = MappoPolicy(actor)
    optimizer = torch.optim.Adam(actor.parameters(), lr=args.lr)
    params = {"seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
              "rescue_weight": args.rescue_weight, "validate_every": args.validate_every,
              "layout_seed": LAYOUT_SEED, "training_worlds": len(train_worlds),
              "validation_worlds": len(validation_worlds), "demonstration_steps": demonstrations.joint_steps}
    if args.study_manifest:
        from scripts.comparison import digest

        params.update(study_manifest_sha256=digest(args.study_manifest), teacher=args.teacher,
                      checkpoint_selection="final_epoch")
        if args.varied_layouts:
            params.update(training_placements=TRAIN_LAYOUTS, training_worlds_sha256=fingerprint(tuple(train_worlds)))
    (args.out / "config.json").write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
    best = None
    validation_steps = 0
    with (args.out / "metrics.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            loss = fit_epoch(actor, optimizer, demonstrations, batch_size=args.batch_size,
                             rescue_weight=args.rescue_weight, generator=generator)
            row = {"epoch": epoch, "loss": loss}
            if epoch % args.validate_every == 0 or epoch == args.epochs:
                with torch.random.fork_rng(devices=[]):
                    val = evaluate(policy, validation_worlds, seed=0, keep_episodes=True)
                validation_steps += sum(e["ticks_charged"] for e in val["episodes"])
                metrics = val["overall"]
                quality = validation_rank(metrics)
                row.update(validation=metrics, validation_steps=validation_steps)
                select_checkpoint = epoch == args.epochs if args.study_manifest else best is None or quality > best
                if select_checkpoint:
                    best = quality
                    torch.save({"actor": actor.state_dict(), "cfg": params, "epoch": epoch,
                                "validation": metrics}, args.out / "checkpoint.pt")
                    row["checkpoint_selected"] = True
                print(f"epoch {epoch} loss {loss:.3f} validation F={metrics['feasible_completion']:.3f} "
                      f"I={metrics['infeasible_salvage']:.3f}", flush=True)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()


if __name__ == "__main__":
    main()
