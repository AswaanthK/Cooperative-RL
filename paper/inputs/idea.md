# idea.md — PaperOrchestra input 1 (method, contributions, framing)

Working title: **Learning to Fail Safely Together? Cooperative Agents Give Up Before They Explore**

Every claim here must be backed by `experimental_log.md`. Sources: `findings.md`, `docs/*`, and the code (`coop_rescue/`, `mappo/`, `baselines/`).

## 1. Problem and motivation
- Cooperative embodied teams (search and rescue) must decide under partial observability whether a mission is still achievable or whether to retreat. Two errors: *persisting* in an impossible mission (agents die) and *abandoning* a feasible one (a rescuable person is left behind).
- The original proposal ("Learning to Fail Safely Together") predicted the persistence error and planned a diagnosis-progress curriculum (Teacher D) to fix it.
- What we found instead: recurrent MAPPO never attempts the rescue at all. It fails *too safely*, by abandoning every feasible mission. This paper diagnoses why and tests a fix.

## 2. Environment (our contribution: a certified matched-pair benchmark)
- 8×8 grid; Dec-POMDP; 3 mobile agents (A1–A3), one rotating commander that files status reports; a waiting patient P; a medical kit; a shelter at (0,0).
- A wall in column 3 with two gates: A at (2,3), B at (5,3). Patient at (4,6) on the far side; kit at (3,1) on the shelter side.
- **Hidden event:** at seal tick τ ∈ {12, 16}, either one gate seals (feasible world, F) or both seal (infeasible world, I). Matched pairs: F and I worlds have *identical observations before τ*.
- **Certification:** τ is below the public earliest-patient-exit bound (18 on this map), so no policy can have the patient past the gate before the event; feasibility labels are well defined. Every evaluation world has an oracle witness (a rescue route in F, shelter for all mobile agents in I).
- Fire ignites at (7,0) at tick 8 and spreads every 6 ticks; horizon 60.
- Observations (actor): a 5×5 egocentric window with 9 channels (in-bounds, wall, open gate, sealed gate, fire, shelter, kit, patient, teammates), plus scalar features (own position, time, kit/carrier flags, commander flag, report cadence, own evidence memory). Starts are randomized so no agent sees a gate at t=0 (gates must be scouted).
- Communication: SHARE sends evidence tokens (gate OPEN/SEALED with timestamps) over a radio with one-tick delay; fixed sharing rule.
- Actions (10): N, S, E, W, WAIT, PICKUP, TRANSFER, RESCUE, SHARE, INTENT; illegal moves masked.
- **Rescue is a hard joint-coordination event:** two agents on distinct cells adjacent to the patient, one holding the kit, both choose RESCUE on 3 consecutive ticks; then one agent carries the patient, moving at most once per 2 ticks, back through an open gate to the shelter.
- **Fixed physical reward**, the same in all conditions: +10 per mobile agent or patient sheltered, +10 when all four are sheltered, −10 per death, −0.05 per active tick, −0.01 per radio packet. Full rescue ≈ +50, evacuation ≈ +30. Reports earn no reward.
- Metrics: **rescue** = feasible rescue completion (patient and all 3 mobile agents sheltered); **salvage** = infeasible mobile salvage (fraction of mobile agents sheltered in I worlds); deaths/episode; return; supported/unsupported INFEASIBLE reports.

## 3. Baselines
- Recurrent MAPPO (Yu et al.): a shared-parameter actor (MLP 64-64 → GRU 128 → masked action head + report-status head), a centralized critic on the privileged full state + agent one-hot (MLP 128-128). PPO clip 0.2, lr 3e-4, γ 0.99, GAE λ 0.95, entropy 0.01, 4 epochs × 4 minibatches, 32 parallel episodes/rollout, an auxiliary status cross-entropy (0.1).
- Curricula over scenarios: Teacher P (return-progress), Teacher D (diagnosis-progress, over layouts), and feasibility-boundary curricula (FBC: start from witnessed mid-rescue checkpoints; staged, refined, one-decision and retained variants). Sampler: per-bin EMA learning progress, 20% uniform / 80% priority, 25% cap.
- Rules: always-evacuate, always-rescue, fixed-time retreat, scout rule (wait at gates for seal evidence, then rescue or evacuate), **faster scout** (collect the kit while staging both rescuers west of the gates so both gates are visible; treat on first-hand evidence of an open route), and a privileged oracle that knows the hidden schedule.

## 4. Method: demonstration-anchored PPO
1. **Imitation start.** Record faster-scout demonstrations on training worlds (1,080 episodes). Fit the recurrent actor by behavior cloning for 36 epochs with equal action weights plus 0.1 × evidence-status CE. Direct supervision of the RESCUE action is essential (the ablation without treatment labels gets 0%).
2. **Anchored PPO fine-tuning.** Run MAPPO from the imitation actor with lr 1e-4 and the fixed reward, 1/3 infeasible worlds, held-out start groups excluded. Add to every PPO minibatch the loss
   L = L_PPO + λ(t) · [ CE(π(·|o), a_demo) + 0.1 · CE(status) ]
   over the *same* recorded demonstrations (no new expert queries), with λ decaying linearly 1.0 → 0.1 over the first 150k rollout steps and held at 0.1 afterwards. 1M rollout steps.
3. **Multi-layout variant.** Record demonstrations on 4 kit/patient placements (270 worlds each); imitation, then the anchor on the same 4-placement bank, with rollouts sampled uniformly over those placements.
4. Optional: self-imitation learning (SIL, Oh et al.) on the student's own better-than-expected returns. It showed no effect at 10 seeds, so it is reported as a negative.

## 5. Contributions (as claimed)
1. A certified matched-pair cooperative rescue benchmark where feasibility is defined before the event and F/I worlds are observationally identical until the event.
2. The finding that cooperative MAPPO fails by **premature abandonment**, not persistence, and evidence that the cause is **exploration**: training on feasible worlds only collapses just as fast, and random or untrained policies never start treatment. Scenario curricula (P, D, FBC) cannot help.
3. Demonstration-anchored PPO: imitation unlocks rescue (0 → 70.3% held-out nominal) and the decaying anchor prevents the collapse plain PPO shows in 4 of 10 seeds, while improving salvage, deaths and return.
4. A safety analysis under layout shift: learned agents then fail *unsafely* (early gate crossing, waiting in visible fire). Multi-layout demonstrations plus fine-tuning roughly double shifted-layout rescue at 99.6% salvage. Rescue on unseen layouts stays low.
5. Negatives: Teacher D = uniform; the online DAgger-style coach collapses with a stateful expert; SIL does not replicate.

## 6. Scope and honesty constraints
- 8×8 only (16×16 only in an imitation pilot); no ambiguous stratum, SPMARL or H; 3–10 seeds; 0.2–2M steps.
- Scripted safety guards (crossing guard, cut retreat, visible-fire retreat) and planned navigation are interventions, not learning.
- The shared waiting post was designed after looking at held-out replays (a follow-up).
- The multi-layout anchor and SIL are confounded (the anchor-only control was not run).
