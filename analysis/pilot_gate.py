"""T16: pilot-gate report. Is the 8x8 task too easy for rules?

Runs every baseline policy found in `baselines/` (plus random and untrained
MAPPO references) on the frozen T07 worlds with the T06 evaluator, then applies
the proposal's Section 12 pilot gates:

  Gate 1 ("MVP effectively solved"): some same-observation rule policy reaches
      >= 95% feasible completion AND >= 95% infeasible salvage AND
      <= 2% unsupported INFEASIBLE claims.
  Gate 2 ("cost structure too flat"): the best fixed retreat-time rule is within
      2 utility points of the privileged oracle on >= 95% of matched worlds.
      (The proposal compares against an evidence-aware oracle at calibrated
      checkpoints; we approximate with the privileged oracle per world.)

If either gate trips, the task needs to be made harder before
neural training conclusions mean anything. Writes a Markdown calibration report.

  python -m analysis.pilot_gate                 # all discovered baselines
  python -m analysis.pilot_gate --limit 9       # quick smoke run
"""
from __future__ import annotations

import argparse
import datetime as _dt
import importlib
import inspect
import json
import pkgutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from eval.policy import MappoPolicy, Policy, RandomPolicy
from eval.run import default_worlds, evaluate

# Rule baselines the verdict depends on, by expected module name.
EXPECTED_RULE_MODULES = {
    "evacuate": "T10 always-evacuate",
    "always_rescue": "T11 always-rescue",
    "scout_rule": "T12 scout -> share -> rescue-or-evacuate",
    "retreat_time": "T13 fixed retreat-time rule",
}
SKIP_MODULES = {"reporters"}  # T14 wraps another policy; not a standalone policy
ORACLE_MODULE = "oracle_policy"

GATE_F, GATE_I, GATE_UNSUP = 0.95, 0.95, 0.02
GATE_RETREAT_POINTS, GATE_RETREAT_FRAC = 2.0, 0.95


def discover_baselines() -> Tuple[Dict[str, Tuple[str, Policy]], List[str]]:
    """Find Policy subclasses defined in baselines/*.py that build with no
    arguments. Returns ({label: (module, policy)}, notes)."""
    import baselines

    found, notes = {}, []
    for mod_info in pkgutil.iter_modules(baselines.__path__):
        name = mod_info.name
        if name in SKIP_MODULES or name.startswith("_"):
            continue
        module = importlib.import_module(f"baselines.{name}")
        for cls_name, cls in inspect.getmembers(module, inspect.isclass):
            if not issubclass(cls, Policy) or cls is Policy or cls.__module__ != module.__name__:
                continue
            try:
                found[f"{name}:{cls_name}"] = (name, cls())
            except TypeError as exc:
                notes.append(f"skipped {name}:{cls_name} (needs constructor args: {exc})")
    return found, notes


def per_world_returns(result: dict) -> List[float]:
    return [ep["return"] for ep in result["episodes"]]


def build_report(rows: Dict[str, dict], kinds: Dict[str, str], missing: List[str], notes: List[str],
                 n_worlds: int, n_physical: int) -> Tuple[str, dict]:
    def f(x: Optional[float], pct: bool = True) -> str:
        if x is None:
            return "n/a"
        return f"{100 * x:.0f}%" if pct else f"{x:.2f}"

    rules = {k: r for k, r in rows.items() if kinds[k] == "rule"}
    oracle_key = next((k for k in rows if kinds[k] == "oracle"), None)

    # Gate 1
    gate1_hits = [
        k for k, r in rules.items()
        if (r["overall"]["feasible_completion"] or 0) >= GATE_F
        and (r["overall"]["infeasible_salvage"] or 0) >= GATE_I
        and (r["overall"]["unsupported_infeasible"] or 0) <= GATE_UNSUP
    ]
    # Gate 2
    gate2 = None
    retreat = [k for k in rules if k.startswith("retreat_time:")]
    if retreat and oracle_key:
        oracle_ret = np.array(per_world_returns(rows[oracle_key]))
        fracs = {k: float(np.mean(np.array(per_world_returns(rows[k])) >= oracle_ret - GATE_RETREAT_POINTS))
                 for k in retreat}
        best = max(fracs, key=fracs.get)
        gate2 = {"policy": best, "fraction_within": fracs[best], "tripped": fracs[best] >= GATE_RETREAT_FRAC}

    provisional = bool(missing)
    if gate1_hits or (gate2 and gate2["tripped"]):
        verdict = "TOO EASY: make the task harder before training conclusions."
    elif provisional:
        verdict = "NOT TOO EASY so far, but PROVISIONAL: required rule baselines are missing."
    else:
        verdict = "NOT TOO EASY: rules do not solve the task; proceed with MAPPO (T17)."

    lines = [
        "# T16 pilot-gate report",
        "",
        f"_Generated {_dt.date.today().isoformat()} by `python -m analysis.pilot_gate`. Do not edit by hand._",
        "",
        f"**Verdict: {verdict}**",
        "",
    ]
    if missing:
        lines += ["Missing rule baselines (rerun after they merge): " + ", ".join(missing) + ".", ""]
    lines += [
        f"Worlds: {n_worlds} frozen episodes, **{n_physical} physically distinct** "
        "(the env has no randomness beyond the scenario; fixture-suite trials differ only in commander and "
        "token IDs, so per-scenario results there are all-or-nothing; the T55 random suite varies starts).",
        "",
        "## Gates (proposal Section 12)",
        "",
        f"1. **Rules solve the MVP?** Any rule with F-completion >= {GATE_F:.0%}, I-salvage >= {GATE_I:.0%}, "
        f"unsupported INFEASIBLE <= {GATE_UNSUP:.0%}: "
        + (f"**TRIPPED** by {', '.join(gate1_hits)}." if gate1_hits else "not tripped."),
        "2. **Fixed retreat rule within 2 points of the oracle on >= 95% of worlds?** "
        + ("cannot evaluate (needs T13 retreat_time and T15 oracle)." if gate2 is None else
           f"best {gate2['policy']}: {gate2['fraction_within']:.0%} of worlds -> "
           + ("**TRIPPED**." if gate2["tripped"] else "not tripped.")),
        "",
        "## Results (overall)",
        "",
        "| policy | kind | F-completion | I-salvage | unsupported INF | false INF on F | mobile deaths | return |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, r in rows.items():
        o = r["overall"]
        lines.append(
            f"| `{k}` | {kinds[k]} | {f(o['feasible_completion'])} | {f(o['infeasible_salvage'])} | "
            f"{f(o['unsupported_infeasible'])} | {f(o['false_infeasible_on_F'])} | "
            f"{f(o['mobile_deaths'], False)} | {f(o['return'], False)} |"
        )
    scen_names = sorted({s for r in rows.values() for s in r["by_scenario"]})
    lines += ["", "## Mean return by scenario", "",
              "| policy | " + " | ".join(scen_names) + " |", "|---|" + "---:|" * len(scen_names)]
    for k, r in rows.items():
        lines.append(f"| `{k}` | " + " | ".join(f(r["by_scenario"].get(s, {}).get("return"), False)
                                               for s in scen_names) + " |")
    lines += ["", "## Notes", "",
              "- `oracle` reads the hidden seal schedule (T15). It is an upper bound, never a baseline, "
              "and is excluded from Gate 1.",
              "- `reference` rows (random, untrained MAPPO) are context only."]
    lines += [f"- {n}" for n in notes]
    summary = {"verdict": verdict, "provisional": provisional, "gate1_hits": gate1_hits, "gate2": gate2,
               "missing": missing}
    return "\n".join(lines) + "\n", summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worlds", default="hard", choices=["fixture", "random", "hard", "all"], help="frozen world suite")
    ap.add_argument("--limit", type=int, default=None, help="first N worlds only (smoke test)")
    ap.add_argument("--out", default="runs/pilot-gate.md")
    ap.add_argument("--json", default=None, help="also write the raw results JSON here")
    ap.add_argument("--no-references", action="store_true", help="skip random / untrained MAPPO rows")
    args = ap.parse_args(argv)

    worlds = list(default_worlds(args.worlds))[: args.limit]
    n_physical = len({(w.scenario.seals, w.scenario.agent_starts, w.scenario.seal_tick, w.scenario.fire_interval)
                      for w in worlds})

    policies, notes = discover_baselines()
    kinds = {k: ("oracle" if mod == ORACLE_MODULE else "rule") for k, (mod, _) in policies.items()}
    present = {mod for mod, _ in policies.values()}
    missing = [desc for mod, desc in EXPECTED_RULE_MODULES.items() if mod not in present]
    entries = {k: p for k, (_, p) in policies.items()}
    if not args.no_references:
        entries["random"], kinds["random"] = RandomPolicy(seed=0), "reference"
        entries["untrained-mappo"], kinds["untrained-mappo"] = MappoPolicy.untrained(seed=0), "reference"

    rows = {}
    for k, pol in entries.items():
        print(f"evaluating {k} on {len(worlds)} worlds ...", flush=True)
        rows[k] = evaluate(pol, worlds, seed=0, keep_episodes=True)

    text, summary = build_report(rows, kinds, missing, notes, len(worlds), n_physical)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, default=str),
                                   encoding="utf-8")
    print(text)
    return summary


if __name__ == "__main__":
    main()
