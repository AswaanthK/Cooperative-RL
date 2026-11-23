"""Audit the safe carry window using frozen evaluation trajectories."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from baselines.oracle_policy import burn_times, plan
from eval.trajectory import read_episodes, scenario_from_row


def last_safe_start(cfg, burns, patient) -> int | None:
    """Latest post-seal decision from which the patient can reach shelter."""
    first, last = cfg.seal_tick, cfg.horizon - 1
    answer = None
    # Fire only spreads and gates only close. A carrier can wait for a
    # later safe plan from the same cell if it can start that plan there.
    while first <= last:
        tick = (first + last) // 2
        action, _ = plan(cfg, burns, patient, tick, [cfg.shelter], cadence=2)
        if action is None:
            last = tick - 1
        else:
            answer = tick
            first = tick + 1
    return answer


def audit(path: Path) -> dict:
    groups = defaultdict(lambda: {"episodes": 0, "carries": [], "rescues": 0})
    with path.open(encoding="utf-8") as stream:
        for rows in read_episodes(stream):
            cfg = scenario_from_row(rows[0])
            if not cfg.feasible_by_construction:
                continue
            group = groups[cfg.name]
            group["episodes"] += 1
            group["rescues"] += int(rows[-1]["terminal"]["summary"]["full_completion"])
            first = next((row for row in rows if row["before"]["patient"]["state"] == "waiting"
                          and row["after"]["patient"]["state"] == "carried"), None)
            if first is None:
                continue
            tick = first["tick"] + 1
            patient = tuple(first["after"]["patient"]["pos"])
            burns = burn_times(cfg)
            action, _ = plan(cfg, burns, patient, tick, [cfg.shelter], cadence=2)
            deadline = last_safe_start(cfg, burns, patient)
            group["carries"].append({"episode": first["episode"], "tick": tick, "deadline": deadline,
                                     "safe_route": action is not None})
    for group in groups.values():
        carries = group["carries"]
        lateness = [carry["tick"] - carry["deadline"] for carry in carries
                    if not carry["safe_route"] and carry["deadline"] is not None]
        group["safe_routes"] = sum(carry["safe_route"] for carry in carries)
        group["median_ticks_late"] = median(lateness) if lateness else None
    return dict(groups)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = {run.name: audit(run / "final.jsonl") for run in args.runs}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for run, groups in report.items():
        for name, data in groups.items():
            print(run, name, "carries", len(data["carries"]), "safe routes", data["safe_routes"],
                  "rescues", data["rescues"], "median ticks late", data["median_ticks_late"])


if __name__ == "__main__":
    main()
