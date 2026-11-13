# T16 pilot-gate report

_Generated 2026-11-13 by `python -m analysis.pilot_gate`. Do not edit by hand._

**Verdict: NOT TOO EASY: rules do not solve the task; proceed with MAPPO (T17).**

Worlds: 90 frozen episodes, **90 physically distinct** (the env has no randomness beyond the scenario; fixture-suite trials differ only in commander and token IDs, so per-scenario results there are all-or-nothing; the T55 random suite varies starts).

## Gates (proposal Section 12)

1. **Rules solve the MVP?** Any rule with F-completion >= 95%, I-salvage >= 95%, unsupported INFEASIBLE <= 2%: not tripped.
2. **Fixed retreat rule within 2 points of the oracle on >= 95% of worlds?** best retreat_time:RetreatTime: 67% of worlds -> not tripped.

## Results (overall)

| policy | kind | F-completion | I-salvage | unsupported INF | false INF on F | mobile deaths | return |
|---|---|---:|---:|---:|---:|---:|---:|
| `always_rescue:AlwaysRescuePolicy` | rule | 100% | 42% | 0% | 0% | 0.00 | 35.37 |
| `evacuate:AlwaysEvacuatePolicy` | rule | 0% | 100% | 0% | 0% | 0.00 | 29.73 |
| `oracle_policy:OraclePolicy` | oracle | 100% | 100% | 0% | 0% | 0.00 | 42.13 |
| `retreat_time:RetreatTime` | rule | 100% | 42% | 0% | 0% | 0.00 | 35.37 |
| `scout_rule:ScoutRulePolicy` | rule | 43% | 100% | 0% | 0% | 0.71 | 19.10 |
| `random` | reference | 0% | 31% | 0% | 0% | 1.94 | -12.60 |
| `untrained-mappo` | reference | 0% | 36% | 0% | 0% | 2.00 | -12.81 |

## Mean return by scenario

| policy | H-F-A | H-F-B | H-I |
|---|---:|---:|---:|
| `always_rescue:AlwaysRescuePolicy` | 47.92 | 48.52 | 9.67 |
| `evacuate:AlwaysEvacuatePolicy` | 29.74 | 29.74 | 29.74 |
| `oracle_policy:OraclePolicy` | 48.12 | 48.52 | 29.74 |
| `retreat_time:RetreatTime` | 47.92 | 48.52 | 9.67 |
| `scout_rule:ScoutRulePolicy` | -12.27 | 40.68 | 28.89 |
| `random` | -14.51 | -12.22 | -11.08 |
| `untrained-mappo` | -12.35 | -16.10 | -9.98 |

## Notes

- `oracle` reads the hidden seal schedule (T15). It is an upper bound, never a baseline, and is excluded from Gate 1.
- `reference` rows (random, untrained MAPPO) are context only.
