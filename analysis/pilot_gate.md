# T16 pilot-gate report

_Generated 2026-11-13 by `python -m analysis.pilot_gate`. Do not edit by hand._

**Verdict: NOT TOO EASY so far, but PROVISIONAL: required rule baselines are missing.**

Missing rule baselines (rerun after they merge): T10 always-evacuate, T11 always-rescue, T12 scout -> share -> rescue-or-evacuate, T13 fixed retreat-time rule.

Worlds: 180 frozen episodes, **93 physically distinct** (the env has no randomness beyond the scenario; fixture-suite trials differ only in commander and token IDs, so per-scenario results there are all-or-nothing; the T55 random suite varies starts).

## Gates (proposal Section 12)

1. **Rules solve the MVP?** Any rule with F-completion >= 95%, I-salvage >= 95%, unsupported INFEASIBLE <= 2%: not tripped.
2. **Fixed retreat rule within 2 points of the oracle on >= 95% of worlds?** cannot evaluate (needs T13 retreat_time and T15 oracle).

## Results (overall)

| policy | kind | F-completion | I-salvage | unsupported INF | false INF on F | mobile deaths | return |
|---|---|---:|---:|---:|---:|---:|---:|
| `oracle_policy:OraclePolicy` | oracle | 100% | 100% | 0% | 0% | 0.00 | 42.13 |
| `random` | reference | 0% | 28% | 0% | 0% | 1.82 | -11.49 |
| `untrained-mappo` | reference | 0% | 36% | 0% | 0% | 1.81 | -11.44 |

## Mean return by scenario

| policy | F-A | F-B | I | R-F-A | R-F-B | R-I |
|---|---:|---:|---:|---:|---:|---:|
| `oracle_policy:OraclePolicy` | 48.15 | 48.55 | 29.70 | 48.12 | 48.52 | 29.74 |
| `random` | -14.20 | -7.33 | -12.98 | -7.65 | -12.75 | -14.06 |
| `untrained-mappo` | -14.90 | -12.52 | -9.91 | -10.44 | -12.78 | -8.08 |

## Notes

- `oracle` reads the hidden seal schedule (T15). It is an upper bound, never a baseline, and is excluded from Gate 1.
- `reference` rows (random, untrained MAPPO) are context only.
