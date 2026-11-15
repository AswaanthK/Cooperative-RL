"""Label and count failures in trajectory JSONL files (T23).

  python -m analysis.failures runs/scout.jsonl runs/mappo.jsonl --out runs/failures.json

An episode can have multiple labels. Rates use the eligible episodes, and
are undefined when there are none.

(a) No rescue: a feasible episode in which the patient never reached shelter.
(b) Premature abandonment: a feasible episode in which sheltering reduced
    the surviving active team below two while the patient was still waiting.
(c) Persistence death: a mobile agent died in an infeasible episode at or
    after the seal, and its latest directed behavior since the seal was to
    continue the rescue. Neutral actions do not by themselves indicate intent.
(d) Unused evidence: the team acquired a complete seal certificate in an
    infeasible episode but never made a supported, true INFEASIBLE claim.
    "Not shared" means the commander never had both seals; "not used" means
    the commander had them. This measures use in reports, not policy beliefs.
(e) Unsupported report: at least one accepted report failed its evidence
    audit, including a final report. Ignored report requests do not count.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

from coop_rescue import ScenarioConfig
from coop_rescue.env import DELTAS, PICKUP, RESCUE
from coop_rescue.oracle import bfs
from eval.trajectory import read_episodes, scenario_from_row

LABELS = {
    "a": "No rescue",
    "b": "Premature abandonment",
    "c": "Persistence death",
    "d": "Unused evidence",
    "e": "Unsupported report",
}


def _abandoned(rows: Sequence[dict]) -> bool:
    for row in rows:
        before, after = row["before"], row["after"]
        if before["patient"]["state"] != "waiting" or after["patient"]["state"] != "waiting":
            continue
        # Fire is applied before shelter arrivals. Count surviving agents
        # who were active before this tick's shelter arrivals.
        surviving = [a for a, s in after["agents"].items() if s["alive"] and not before["agents"][a]["sheltered"]]
        remaining = sum(not after["agents"][a]["sheltered"] for a in surviving)
        if len(surviving) >= 2 > remaining:
            return True
    return False


def _persistence_death(rows: Sequence[dict], cfg: ScenarioConfig) -> bool:
    if not rows[-1]["terminal"]["summary"]["mobile_dead"]:
        return False
    # Blueprint distances ignore seals and fire: a blocked step into the
    # chamber can still indicate persistence, as in scripted fixture D.
    to_patient = bfs(cfg, [cfg.patient])
    to_shelter = bfs(cfg, [cfg.shelter])
    pursuing: set[str] = set()
    for row in rows[cfg.seal_tick:]:
        before = row["before"]
        for agent, state in before["agents"].items():
            if not state["alive"] or state["sheltered"]:
                continue
            pos = tuple(state["pos"])
            action = row["actions"].get(agent)
            if action == PICKUP and before["kit_pos"] == state["pos"] and not state["has_kit"]:
                pursuing.add(agent)
            elif action == RESCUE and before["patient"]["state"] == "waiting":
                if sum(abs(x - y) for x, y in zip(pos, before["patient"]["pos"])) == 1:
                    pursuing.add(agent)
            elif action in DELTAS:
                dr, dc = DELTAS[action]
                target = (pos[0] + dr, pos[1] + dc)
                if pos in to_shelter and target in to_shelter and to_shelter[target] < to_shelter[pos]:
                    pursuing.discard(agent)
                elif pos in to_patient and target in to_patient and to_patient[target] < to_patient[pos]:
                    pursuing.add(agent)
        if any(event["agent"] in pursuing for event in row["deaths"]):
            return True
    return False


def classify_episode(rows: Sequence[dict]) -> dict:
    """Return the labels and eligibility facts for one complete episode."""
    if not rows or "terminal" not in rows[-1]:
        raise ValueError("failure classification requires one complete episode")
    terminal = rows[-1]["terminal"]
    summary = terminal["summary"]
    world = rows[0]["world"]
    audits = [row["audit"] for row in rows if row["audit"] is not None]
    if terminal["audit"] is not None:
        audits.append(terminal["audit"])
    feasible = summary["feasible"]
    no_rescue = feasible and not summary["patient_safe"]
    has_team_evidence = not feasible and summary["first_union_cert"] is not None
    diagnosed = any(a["status"] == "INFEASIBLE" and a["supported"] and not a["false"] for a in audits)
    evidence_gap = None
    if has_team_evidence and not diagnosed:
        commander_knew = (
            summary["first_commander_cert"] is not None
            or rows[-1]["after"]["commander_evidence"] == "INFEASIBLE"
        )
        evidence_gap = "not_used" if commander_knew else "not_shared"
    flags = {
        "a": no_rescue,
        "b": no_rescue and _abandoned(rows),
        "c": not feasible and _persistence_death(rows, scenario_from_row(rows[0])),
        "d": evidence_gap is not None,
        "e": any(not a["supported"] for a in audits),
    }
    return {
        "policy": world["policy"], "episode": rows[0]["episode"], "scenario": summary["scenario"],
        "world_seed": world["seed"], "feasible": feasible, "has_team_evidence": has_team_evidence,
        "labels": [code for code, flagged in flags.items() if flagged], "evidence_gap": evidence_gap,
    }


def summarize_failures(episodes: Iterable[dict]) -> dict:
    """Group labeled episodes by policy, retaining each rate's denominator."""
    groups = defaultdict(list)
    for episode in episodes:
        groups[episode["policy"]].append(episode)
    table = {}
    for policy, group in groups.items():
        feasible = sum(e["feasible"] for e in group)
        eligible = {
            "a": feasible, "b": feasible, "c": len(group) - feasible,
            "d": sum(e["has_team_evidence"] for e in group), "e": len(group),
        }
        rates = {}
        for code, total in eligible.items():
            count = sum(code in e["labels"] for e in group)
            rates[code] = {"count": count, "eligible": total, "percent": 100 * count / total if total else None}
        table[policy] = {"episodes": len(group), "rates": rates}
    return table


def format_table(table: dict) -> str:
    """Format a Markdown comparison table; dashes denote no eligible worlds."""
    header = ("Policy", "Episodes", *(f"({code}) {name}" for code, name in LABELS.items()))
    lines = ["| " + " | ".join(header) + " |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for policy, summary in table.items():
        vals = [policy.replace("|", "\\|").replace("\n", " "), str(summary["episodes"])]
        for code in LABELS:
            rate = summary["rates"][code]
            vals.append("—" if rate["percent"] is None else
                        f"{rate['percent']:.1f}% ({rate['count']}/{rate['eligible']})")
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traces", type=Path, nargs="+", help="Complete JSONL files from eval.trajectory")
    parser.add_argument("--out", type=Path, help="Also save per-episode labels and rates as JSON")
    args = parser.parse_args(argv)
    episodes = []
    try:
        for path in args.traces:
            with path.open(encoding="utf-8") as stream:
                for rows in read_episodes(stream):
                    episode = classify_episode(rows)
                    episode["trace"] = str(path)
                    episodes.append(episode)
        if not episodes:
            raise ValueError("no complete episodes in the supplied trajectories")
        table = summarize_failures(episodes)
        if args.out:
            result = {"labels": LABELS, "by_policy": table, "episodes": episodes}
            args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(format_table(table))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
