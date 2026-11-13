# T16 pilot-gate report

_Generated 2026-11-13 by `python -m analysis.pilot_gate`. Do not edit by hand._

**Verdict: TOO EASY: make the task harder (TASKS.md 3b) before training conclusions.**

Worlds: 180 frozen episodes, **93 physically distinct** (the env has no randomness beyond the scenario; fixture-suite trials differ only in commander and token IDs, so per-scenario results there are all-or-nothing; the T55 random suite varies starts).

## Gates (proposal Section 12)

1. **Rules solve the MVP?** Any rule with F-completion >= 95%, I-salvage >= 95%, unsupported INFEASIBLE <= 2%: **TRIPPED** by scout_rule:ScoutRulePolicy.
2. **Fixed retreat rule within 2 points of the oracle on >= 95% of worlds?** best retreat_time:RetreatTime: 67% of worlds -> not tripped.

## Results (overall)

| policy | kind | F-completion | I-salvage | unsupported INF | false INF on F | mobile deaths | return |
|---|---|---:|---:|---:|---:|---:|---:|
| `always_rescue:AlwaysRescuePolicy` | rule | 100% | 33% | 0% | 0% | 0.00 | 34.49 |
| `evacuate:AlwaysEvacuatePolicy` | rule | 0% | 100% | 0% | 0% | 0.00 | 29.72 |
| `oracle_policy:OraclePolicy` | oracle | 100% | 100% | 0% | 0% | 0.00 | 42.13 |
| `retreat_time:RetreatTime` | rule | 100% | 33% | 0% | 0% | 0.00 | 34.49 |
| `scout_rule:ScoutRulePolicy` | rule | 97% | 100% | 0% | 0% | 0.02 | 40.37 |
| `random` | reference | 0% | 28% | 0% | 0% | 1.82 | -11.49 |
| `untrained-mappo` | reference | 0% | 36% | 0% | 0% | 1.81 | -11.44 |

## Mean return by scenario

| policy | F-A | F-B | I | R-F-A | R-F-B | R-I |
|---|---:|---:|---:|---:|---:|---:|
| `always_rescue:AlwaysRescuePolicy` | 47.95 | 48.55 | 7.00 | 47.92 | 48.52 | 7.00 |
| `evacuate:AlwaysEvacuatePolicy` | 29.70 | 29.70 | 29.70 | 29.74 | 29.74 | 29.74 |
| `oracle_policy:OraclePolicy` | 48.15 | 48.55 | 29.70 | 48.12 | 48.52 | 29.74 |
| `retreat_time:RetreatTime` | 47.95 | 48.55 | 7.00 | 47.92 | 48.52 | 7.00 |
| `scout_rule:ScoutRulePolicy` | 47.41 | 47.39 | 28.97 | 42.08 | 47.39 | 29.00 |
| `random` | -14.20 | -7.33 | -12.98 | -7.65 | -12.75 | -14.06 |
| `untrained-mappo` | -14.90 | -12.52 | -9.91 | -10.44 | -12.78 | -8.08 |

## Notes

- `oracle` reads the hidden seal schedule (T15). It is an upper bound, never a baseline, and is excluded from Gate 1.
- `reference` rows (random, untrained MAPPO) are context only.
