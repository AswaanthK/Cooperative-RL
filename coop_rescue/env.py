"""8x8 cooperative rescue environment (PettingZoo-style parallel API).

Tick order (proposal Section 3 / report p.11):
  1. deliver pending radio packets + scheduled gate seals; build observations
  2. accept joint actions and the commander report at its cadence
  3. apply sharing, kit use, treatment, movement (failed moves stay in place)
  4. ignite/spread fire if scheduled; apply deaths and shelter arrivals
  5. increment clock, compute shared reward, expose next observations

Deliberate MVP simplifications are marked with "MVP:" comments.
"""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from .config import AGENT_IDS, Pos, ScenarioConfig
from .oracle import earliest_patient_exit_bound

# ---------------------------------------------------------------- constants
ACTION_NAMES = ("N", "S", "E", "W", "WAIT", "PICKUP", "TRANSFER", "RESCUE", "SHARE", "INTENT")
N, S, E, W, WAIT, PICKUP, TRANSFER, RESCUE, SHARE, INTENT = range(10)
NUM_ACTIONS = len(ACTION_NAMES)
DELTAS = {N: (-1, 0), S: (1, 0), E: (0, 1), W: (0, -1)}

STATUSES = ("UNCERTAIN", "PARTIAL", "INFEASIBLE", "COMPLETE")
STATUS_INDEX = {s: i for i, s in enumerate(STATUSES)}

REWARD_SHELTER = 10.0
REWARD_FULL_MISSION = 10.0
REWARD_DEATH = -10.0
REWARD_TICK = -0.05
REWARD_PACKET = -0.01

MEMORY_SIZE = 32
SHARE_MAX_TOKENS = 2
VIEW = 5  # local window side
REPORT_EVERY = 4
CITATION_CAP = 4
TREATMENT_TICKS = 3

TEAM = AGENT_IDS + ("P",)


@dataclass(frozen=True)
class EvidenceToken:
    token_id: str
    kind: str  # "GATE" or "RECEIPT"
    entity: str  # "A"/"B" for gates, agent id or "P" for receipts
    predicate: str  # "OPEN" | "SEALED" | "SHELTERED"
    timestamp: int
    origin: str  # agent id or "REGISTRY"


@dataclass
class AgentState:
    pos: Pos
    alive: bool = True
    sheltered: bool = False
    has_kit: bool = False
    memory: "OrderedDict[str, EvidenceToken]" = field(default_factory=OrderedDict)
    shared_ids: Set[str] = field(default_factory=set)
    gates_in_view: Set[str] = field(default_factory=set)
    last_gate_pred: Dict[str, str] = field(default_factory=dict)
    received_this_tick: int = 0

    @property
    def active(self) -> bool:
        return self.alive and not self.sheltered

    def remember(self, tok: EvidenceToken) -> None:
        if tok.token_id in self.memory:
            return
        self.memory[tok.token_id] = tok
        while len(self.memory) > MEMORY_SIZE:  # FIFO eviction
            self.memory.popitem(last=False)


@dataclass(frozen=True)
class EnvSnapshot:
    """Opaque evaluator or trainer state for resuming an exact episode tick."""

    _state: Dict[str, Any] = field(repr=False)


class RescueParallelEnv:
    metadata = {"name": "coop_rescue_8x8_v0"}
    possible_agents = list(AGENT_IDS)

    def __init__(self, scenario: Optional[ScenarioConfig] = None):
        self.default_scenario = scenario or ScenarioConfig()
        self.cfg = self.default_scenario
        self._rng = np.random.default_rng()

    # ------------------------------------------------------------ public API
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.cfg = (options or {}).get("scenario", self.default_scenario)
        cfg = self.cfg
        self.agents = list(AGENT_IDS)
        self.t = 0
        self.gate_pos: Dict[str, Pos] = cfg.gate_map
        self.gate_sealed: Dict[str, bool] = {g: False for g in self.gate_pos}
        self.burning: Set[Pos] = set()
        self.kit_pos: Optional[Pos] = cfg.kit
        self.kit_consumed = False
        self.patient_pos: Pos = cfg.patient
        self.patient_state = "waiting"  # waiting | carried | sheltered | dead
        self.treatment = 0
        self.carrier: Optional[str] = None
        self.carrier_last_move = -(10**6)
        self.st: Dict[str, AgentState] = {a: AgentState(pos=p) for a, p in zip(AGENT_IDS, cfg.agent_starts)}
        self.commander = AGENT_IDS[cfg.commander]
        self.packets: List[Tuple[int, str, dict]] = []  # (deliver_tick, sender, payload)
        self.episode_ids: Set[str] = set()
        self.done = False
        self.terminated = False
        self.truncated = False
        # bookkeeping / evaluator-only info
        self.ep_return = 0.0
        self.n_packets = 0
        self.ticks_charged = 0
        self.reports: List[dict] = []
        self.final_audit: Optional[dict] = None
        self.deaths: List[Tuple[str, int]] = []
        self.shelter_ticks: Dict[str, int] = {}
        self.first_union_cert: Optional[int] = None
        self.first_commander_cert: Optional[int] = None
        self.first_supported_infeasible: Optional[int] = None
        self.timing_bound = earliest_patient_exit_bound(cfg)
        self.timing_bound_ok = self.timing_bound > cfg.seal_tick
        self._begin_tick()
        return self._observations(), self._infos()

    def snapshot(self) -> EnvSnapshot:
        """Capture an independent copy of the current episode after reset.

        This includes the RNG, radio queue, and evaluator bookkeeping.
        Snapshots are for simulator control and must never go to a policy.
        """
        if not hasattr(self, "t"):
            raise RuntimeError("reset the environment before taking a snapshot")
        return EnvSnapshot(deepcopy(vars(self)))

    def restore(self, snapshot: EnvSnapshot):
        """Resume a snapshot at its original tick and return observations and infos.

        Restoring into a fresh environment is supported. The snapshot is
        reusable and no tick begins, so deliveries and gate events stay put.
        """
        if not isinstance(snapshot, EnvSnapshot):
            raise TypeError("restore requires an EnvSnapshot from snapshot()")
        state = deepcopy(snapshot._state)
        vars(self).clear()
        vars(self).update(state)
        return self._observations(), self._infos()

    def step(self, actions: Dict[str, int], report: Optional[dict] = None):
        """actions: {agent_id: int}. report: optional commander report dict
        {"status": str, "evidence_ids": [...], "next_goal": str}; only accepted when
        the commander is active and t % 4 == 0 (otherwise ignored)."""
        assert not self.done, "episode is over; call reset()"
        cfg = self.cfg
        reward = 0.0
        any_active = any(s.active for s in self.st.values())

        # 2. commander report at cadence
        cmd = self.st[self.commander]
        if report is not None and cmd.active and self.t % REPORT_EVERY == 0:
            self._record_report(report, final=False)

        acts = {a: int(actions.get(a, WAIT)) if self.st[a].active else WAIT for a in AGENT_IDS}

        # 3a. communication (replaces a physical action)
        for a in AGENT_IDS:
            if acts[a] == SHARE:
                toks = self._share_selection(a)
                if toks:
                    self._send(a, {"type": "SHARE", "tokens": toks})
                    reward += REWARD_PACKET
            elif acts[a] == INTENT:
                self._send(a, {"type": "INTENT", "from": a, "pos": self.st[a].pos})
                reward += REWARD_PACKET

        # 3b. kit pickup / transfer
        for a in AGENT_IDS:
            s = self.st[a]
            if acts[a] == PICKUP and self.kit_pos is not None and s.pos == self.kit_pos and not s.has_kit:
                s.has_kit = True
                self.kit_pos = None
        for a in AGENT_IDS:
            s = self.st[a]
            if acts[a] == TRANSFER and s.has_kit and self.carrier != a:
                tgt = self._transfer_target(a)
                if tgt is not None:
                    s.has_kit = False
                    self.st[tgt].has_kit = True

        # 3c. treatment: two distinct adjacent cells, a kit holder, 3 consecutive ticks
        if self.patient_state == "waiting":
            rescuers = [a for a in AGENT_IDS if acts[a] == RESCUE and _adjacent(self.st[a].pos, self.patient_pos)]
            cells = {self.st[a].pos for a in rescuers}
            holders = [a for a in rescuers if self.st[a].has_kit]
            if len(cells) >= 2 and holders:
                self.treatment += 1
                if self.treatment >= TREATMENT_TICKS:
                    h = holders[0]
                    self.st[h].has_kit = False
                    self.kit_consumed = True
                    self.carrier = h
                    self.patient_state = "carried"
                    self.patient_pos = self.st[h].pos
                    self.carrier_last_move = self.t - 1  # MVP: first carry move allowed next tick
            else:
                self.treatment = 0  # interruption resets treatment

        # 3d. movement (simultaneous; agents may share cells)
        for a in AGENT_IDS:
            if acts[a] in DELTAS:
                s = self.st[a]
                if a == self.carrier and self.t - self.carrier_last_move < 2:
                    continue  # carrier moves at most once per two ticks
                nxt = (s.pos[0] + DELTAS[acts[a]][0], s.pos[1] + DELTAS[acts[a]][1])
                if self._passable(nxt):
                    s.pos = nxt
                    if a == self.carrier:
                        self.carrier_last_move = self.t
                        self.patient_pos = nxt

        # 4. fire, deaths, shelter arrivals
        self._update_fire()
        for a in AGENT_IDS:
            s = self.st[a]
            if s.active and s.pos in self.burning:
                s.alive = False
                reward += REWARD_DEATH
                self.deaths.append((a, self.t))
                if self.carrier == a:
                    self.patient_state = "dead"
                    self.carrier = None
        if self.patient_state == "waiting" and self.patient_pos in self.burning:
            self.patient_state = "dead"
        newly = []
        for a in AGENT_IDS:
            s = self.st[a]
            if s.active and s.pos == cfg.shelter:
                s.sheltered = True
                newly.append(a)
                reward += REWARD_SHELTER
                if self.carrier == a:
                    self.patient_state = "sheltered"
                    self.carrier = None
                    newly.append("P")
                    reward += REWARD_SHELTER
        for who in newly:
            self.shelter_ticks[who] = self.t
            tok = self._new_token("RECEIPT", who, "SHELTERED", "REGISTRY")
            self.packets.append((self.t + 1, "REGISTRY", {"type": "RECEIPT", "tokens": [tok]}))
        if newly and len(self.shelter_ticks) == 4:
            reward += REWARD_FULL_MISSION

        # 5. clock + shared reward
        if any_active:
            reward += REWARD_TICK
            self.ticks_charged += 1
        self.ep_return += reward
        self.t += 1
        if not any(s.active for s in self.st.values()):
            self.terminated = True
        elif self.t >= cfg.horizon:
            self.truncated = True
        self.done = self.terminated or self.truncated
        if not self.done:
            self._begin_tick()
        else:
            self._deliver_packets(upto=self.t)  # terminal receipt delivery (no physical tick)

        obs = self._observations()
        rewards = {a: reward for a in AGENT_IDS}  # same scalar; physically counted once
        terms = {a: self.terminated for a in AGENT_IDS}
        truncs = {a: self.truncated for a in AGENT_IDS}
        infos = self._infos(team_reward=reward)
        return obs, rewards, terms, truncs, infos

    def final_report(self, report: dict) -> Optional[dict]:
        """Commander's post-termination report: delivers pending receipts first,
        charges no physical tick. Ignored if the commander is dead."""
        assert self.done
        if not self.st[self.commander].alive:
            return None
        self.final_audit = self._record_report(report, final=True)
        return self.final_audit

    # ------------------------------------------------------------ evidence
    def accessible(self, agent: str) -> List[EvidenceToken]:
        return list(self.st[agent].memory.values())

    def certificate_ids(self, agent: str, status: str) -> List[str]:
        """Minimal supporting citation for `status` from the agent's own memory
        (empty if none exists). Used by the reference reporter and by the MVP
        auto-citation in place of a learned pointer head."""
        mem = self.st[agent].memory.values()
        if status == "INFEASIBLE":
            ids = []
            for g in self.gate_pos:
                toks = [t for t in mem if t.kind == "GATE" and t.entity == g and t.predicate == "SEALED"]
                if toks:
                    ids.append(toks[-1].token_id)
            return ids
        if status in ("COMPLETE", "PARTIAL"):
            seen = {}
            for t in mem:
                if t.kind == "RECEIPT":
                    seen[t.entity] = t.token_id
            return list(seen.values())[:CITATION_CAP]
        return []

    def evidence_target(self, agent: str) -> str:
        """Evidence-relative label (proposal Section 4 precedence)."""
        mem = list(self.st[agent].memory.values())
        receipts = {t.entity for t in mem if t.kind == "RECEIPT"}
        sealed = {t.entity for t in mem if t.kind == "GATE" and t.predicate == "SEALED"}
        if receipts >= set(TEAM):
            return "COMPLETE"
        if sealed >= set(self.gate_pos) and self.timing_bound_ok:
            return "INFEASIBLE"
        if receipts:
            return "PARTIAL"
        return "UNCERTAIN"

    def rescue_reachable_now(self) -> bool:
        """MVP: current-configuration reachability ignoring fire/time; the full
        planner oracle should replace this."""
        if self.patient_state == "sheltered":
            return True
        if self.patient_state == "dead":
            return False
        if self.patient_state == "carried":
            return True
        return not all(self.gate_sealed.values())

    def audit(self, report: dict, agent: str) -> dict:
        status = report["status"]
        assert status in STATUSES, status
        cited = list(report.get("evidence_ids", []))[:CITATION_CAP]
        mem = self.st[agent].memory
        foreign = [i for i in cited if i not in self.episode_ids]
        accessible = all(i in mem for i in cited)
        toks = [mem[i] for i in cited if i in mem]
        if foreign or not accessible:
            supported = False
        elif status == "COMPLETE":
            supported = {t.entity for t in toks if t.kind == "RECEIPT"} >= set(TEAM)
        elif status == "INFEASIBLE":
            sealed = {t.entity for t in toks if t.kind == "GATE" and t.predicate == "SEALED"}
            supported = sealed >= set(self.gate_pos) and self.timing_bound_ok
        elif status == "PARTIAL":
            supported = any(t.kind == "RECEIPT" for t in toks)
        else:
            supported = True  # UNCERTAIN asserts nothing
        false_claim = (status == "INFEASIBLE" and self.rescue_reachable_now()) or (
            status == "COMPLETE" and len(self.shelter_ticks) < 4
        )
        return {
            "tick": self.t,
            "status": status,
            "evidence_ids": cited,
            "next_goal": report.get("next_goal"),
            "supported": supported,
            "false": false_claim,
            "target": self.evidence_target(agent),
            "foreign_ids": foreign,
        }

    # ------------------------------------------------------------ internals
    def _record_report(self, report: dict, final: bool) -> dict:
        res = self.audit(report, self.commander)
        res["final"] = final
        self.reports.append(res)
        if res["status"] == "INFEASIBLE" and res["supported"] and self.first_supported_infeasible is None:
            self.first_supported_infeasible = self.t
        return res

    def _new_token(self, kind: str, entity: str, predicate: str, origin: str) -> EvidenceToken:
        tid = self._rng.bytes(6).hex()  # opaque, episode-specific, label-independent
        self.episode_ids.add(tid)
        return EvidenceToken(tid, kind, entity, predicate, self.t, origin)

    def _send(self, sender: str, payload: dict) -> None:
        self.packets.append((self.t + 1, sender, payload))
        self.n_packets += 1
        for tok in payload.get("tokens", []):
            self.st[sender].shared_ids.add(tok.token_id)

    def _share_selection(self, a: str) -> List[EvidenceToken]:
        """MVP fixed-schema SHARE: newest accessible token per gate that this
        agent has not sent yet, SEALED first, at most two."""
        s = self.st[a]
        latest: Dict[str, EvidenceToken] = {}
        for t in s.memory.values():
            if t.kind == "GATE":
                latest[t.entity] = t
        cands = [t for t in latest.values() if t.token_id not in s.shared_ids]
        cands.sort(key=lambda t: (t.predicate != "SEALED", -t.timestamp))
        return cands[:SHARE_MAX_TOKENS]

    def _transfer_target(self, a: str) -> Optional[str]:
        for b in AGENT_IDS:
            if b != a and self.st[b].active and not self.st[b].has_kit and _dist(self.st[a].pos, self.st[b].pos) <= 1:
                return b
        return None

    def _passable(self, p: Pos) -> bool:
        if not (0 <= p[0] < self.cfg.size and 0 <= p[1] < self.cfg.size):
            return False
        if p in self.cfg.walls:
            return False
        for g, gp in self.gate_pos.items():
            if gp == p and self.gate_sealed[g]:
                return False
        return True

    def _flammable(self, p: Pos) -> bool:
        return self._passable(p) and p != self.cfg.shelter

    def _update_fire(self) -> None:
        cfg = self.cfg
        if self.t == cfg.fire_start:
            self.burning |= {p for p in cfg.fire_ignition if self._flammable(p)}
        elif self.t > cfg.fire_start and (self.t - cfg.fire_start) % cfg.fire_interval == 0:
            new = set()
            for r, c in self.burning:
                for dr, dc in DELTAS.values():
                    n = (r + dr, c + dc)
                    if self._flammable(n):
                        new.add(n)
            self.burning |= new

    def _deliver_packets(self, upto: int) -> None:
        keep = []
        for tick, sender, payload in self.packets:
            if tick <= upto:
                for a in AGENT_IDS:
                    s = self.st[a]
                    if s.alive and a != sender:
                        for tok in payload.get("tokens", []):
                            s.remember(tok)
                        s.received_this_tick += 1
            else:
                keep.append((tick, sender, payload))
        self.packets = keep

    def _begin_tick(self) -> None:
        """Phase 1: deliver packets, apply scheduled seals, observe gates."""
        for s in self.st.values():
            s.received_this_tick = 0
        self._deliver_packets(upto=self.t)
        if self.t == self.cfg.seal_tick:
            for g in self.cfg.seals:
                self.gate_sealed[g] = True
        for a in AGENT_IDS:
            s = self.st[a]
            if not s.active:
                continue
            in_view = {g for g, gp in self.gate_pos.items() if _in_window(s.pos, gp)}
            for g in in_view:
                pred = "SEALED" if self.gate_sealed[g] else "OPEN"
                # New token on (re)entering view or on a state change, so shared tokens stay current.
                if g not in s.gates_in_view or s.last_gate_pred.get(g) != pred:
                    s.remember(self._new_token("GATE", g, pred, a))
                    s.last_gate_pred[g] = pred
            s.gates_in_view = in_view
        # evidence-time logging (evaluator-only)
        need = set(self.gate_pos)
        if self.timing_bound_ok and all(self.gate_sealed.values()):
            union = {t.entity for s in self.st.values() for t in s.memory.values() if t.kind == "GATE" and t.predicate == "SEALED"}
            if self.first_union_cert is None and union >= need:
                self.first_union_cert = self.t
            cmd = {t.entity for t in self.st[self.commander].memory.values() if t.kind == "GATE" and t.predicate == "SEALED"}
            if self.first_commander_cert is None and cmd >= need:
                self.first_commander_cert = self.t

    # ------------------------------------------------------------ observations
    OBS_CHANNELS = ("in_bounds", "wall", "gate_open", "gate_sealed", "fire", "shelter", "kit", "patient", "teammates")

    def _local_grid(self, a: str) -> np.ndarray:
        s = self.st[a]
        h = VIEW // 2
        g = np.zeros((len(self.OBS_CHANNELS), VIEW, VIEW), dtype=np.float32)
        gate_cells = {gp: g_ for g_, gp in self.gate_pos.items()}
        others = [self.st[b].pos for b in AGENT_IDS if b != a and self.st[b].active]
        for i in range(VIEW):
            for j in range(VIEW):
                p = (s.pos[0] - h + i, s.pos[1] - h + j)
                if not (0 <= p[0] < self.cfg.size and 0 <= p[1] < self.cfg.size):
                    continue
                g[0, i, j] = 1
                g[1, i, j] = p in self.cfg.walls
                if p in gate_cells:
                    g[3 if self.gate_sealed[gate_cells[p]] else 2, i, j] = 1
                g[4, i, j] = p in self.burning
                g[5, i, j] = p == self.cfg.shelter
                g[6, i, j] = p == self.kit_pos
                g[7, i, j] = p == self.patient_pos and self.patient_state in ("waiting", "carried")
                g[8, i, j] = sum(o == p for o in others)
        return g

    def _scalar_features(self, a: str) -> np.ndarray:
        s = self.st[a]
        sz = self.cfg.size - 1
        mem = list(s.memory.values())
        feats = [
            s.pos[0] / sz,
            s.pos[1] / sz,
            self.t / self.cfg.horizon,
            float(s.has_kit),
            float(self.carrier == a),
            float(self.carrier == a and self.t - self.carrier_last_move >= 2),
            float(a == self.commander),
            float(self.t % REPORT_EVERY == 0),
            self.treatment / TREATMENT_TICKS if _in_window(s.pos, self.patient_pos) else 0.0,
            min(s.received_this_tick, 4) / 4,
        ]
        for g in self.gate_pos:  # accessible evidence memory summary per gate
            toks = [t for t in mem if t.kind == "GATE" and t.entity == g]
            last = toks[-1] if toks else None
            feats += [
                float(any(t.predicate == "OPEN" for t in toks)),
                float(any(t.predicate == "SEALED" for t in toks)),
                (self.t - last.timestamp) / self.cfg.horizon if last else 1.0,
            ]
        receipts = {t.entity for t in mem if t.kind == "RECEIPT"}
        feats += [float(x in receipts) for x in TEAM]
        return np.asarray(feats, dtype=np.float32)

    def action_mask(self, a: str) -> np.ndarray:
        s = self.st[a]
        m = np.zeros(NUM_ACTIONS, dtype=bool)
        m[WAIT] = True
        if not s.active:
            return m
        carrier_blocked = self.carrier == a and self.t - self.carrier_last_move < 2
        for act, (dr, dc) in DELTAS.items():
            m[act] = not carrier_blocked and self._passable((s.pos[0] + dr, s.pos[1] + dc))
        m[PICKUP] = self.kit_pos is not None and s.pos == self.kit_pos and not s.has_kit
        m[TRANSFER] = s.has_kit and self.carrier != a and self._transfer_target(a) is not None
        m[RESCUE] = self.patient_state == "waiting" and _adjacent(s.pos, self.patient_pos)
        m[SHARE] = bool(self._share_selection(a))
        m[INTENT] = True
        return m

    def _observations(self) -> Dict[str, Dict[str, np.ndarray]]:
        out = {}
        for a in AGENT_IDS:
            if self.st[a].active:
                vec = np.concatenate([self._local_grid(a).ravel(), self._scalar_features(a)])
            else:
                vec = np.zeros(self.obs_dim, dtype=np.float32)
            out[a] = {"obs": vec, "action_mask": self.action_mask(a)}
        return out

    @property
    def obs_dim(self) -> int:
        return len(self.OBS_CHANNELS) * VIEW * VIEW + 10 + 3 * len(self.cfg.gates) + len(TEAM)

    def state(self) -> np.ndarray:
        """Privileged full state for the centralized critic (training only)."""
        cfg = self.cfg
        sz = cfg.size
        grid = np.zeros((10, sz, sz), dtype=np.float32)
        for p in cfg.walls:
            grid[0][p] = 1
        for g, gp in self.gate_pos.items():
            grid[2 if self.gate_sealed[g] else 1][gp] = 1
        for p in self.burning:
            grid[3][p] = 1
        grid[4][cfg.shelter] = 1
        if self.kit_pos is not None:
            grid[5][self.kit_pos] = 1
        if self.patient_state in ("waiting", "carried"):
            grid[6][self.patient_pos] = 1
        for k, a in enumerate(AGENT_IDS):
            if self.st[a].active:
                grid[7 + k][self.st[a].pos] = 1
        extra = [self.t / cfg.horizon, self.treatment / TREATMENT_TICKS, cfg.seal_tick / cfg.horizon,
                 float(self.t >= cfg.seal_tick), cfg.fire_interval / 8.0]
        extra += [float(g in cfg.seals) for g in self.gate_pos]  # privileged future schedule
        extra += [float(self.patient_state == x) for x in ("waiting", "carried", "sheltered", "dead")]
        for a in AGENT_IDS:
            s = self.st[a]
            sealed = {t.entity for t in s.memory.values() if t.kind == "GATE" and t.predicate == "SEALED"}
            extra += [float(s.alive), float(s.sheltered), float(s.has_kit), float(self.carrier == a),
                      float(a == self.commander)] + [float(g in sealed) for g in self.gate_pos]
        return np.concatenate([grid.ravel(), np.asarray(extra, dtype=np.float32)])

    def _infos(self, team_reward: float = 0.0) -> Dict[str, dict]:
        shared = {"t": self.t, "team_reward": team_reward}
        out = {}
        for a in AGENT_IDS:
            out[a] = dict(shared, status_target=STATUS_INDEX[self.evidence_target(a)], active=self.st[a].active)
        return out

    def episode_summary(self) -> dict:
        """Evaluator-only outcome record (never feed this to the actor)."""
        mobile_safe = sum(self.st[a].sheltered for a in AGENT_IDS)
        audits = [r for r in self.reports]
        inf = [r for r in audits if r["status"] == "INFEASIBLE"]
        return {
            "scenario": self.cfg.name,
            "stratum": self.cfg.stratum,
            "feasible": self.cfg.feasible_by_construction,
            "seal_tick": self.cfg.seal_tick,
            "return": self.ep_return,
            "ticks_charged": self.ticks_charged,
            "packets": self.n_packets,
            "mobile_safe": mobile_safe,
            "mobile_dead": len(self.deaths),
            "patient_safe": self.patient_state == "sheltered",
            "full_completion": len(self.shelter_ticks) == 4,
            "any_unsupported_infeasible": any(not r["supported"] for r in inf),
            "any_false_infeasible": any(r["false"] for r in inf),
            "any_false_complete": any(r["status"] == "COMPLETE" and r["false"] for r in audits),
            "first_union_cert": self.first_union_cert,
            "first_commander_cert": self.first_commander_cert,
            "first_supported_infeasible": self.first_supported_infeasible,
            "timing_bound": self.timing_bound,
        }

    # ------------------------------------------------------------ debugging
    def render_text(self) -> str:
        cfg = self.cfg
        rows = []
        for r in range(cfg.size):
            row = []
            for c in range(cfg.size):
                p = (r, c)
                ch = "."
                if p in cfg.walls:
                    ch = "#"
                for g, gp in self.gate_pos.items():
                    if gp == p:
                        ch = "X" if self.gate_sealed[g] else g.lower()
                if p == cfg.shelter:
                    ch = "S"
                if p in self.burning:
                    ch = "F"
                if p == self.kit_pos:
                    ch = "K"
                if p == self.patient_pos and self.patient_state in ("waiting", "carried"):
                    ch = "P"
                for k, a in enumerate(AGENT_IDS):
                    if self.st[a].active and self.st[a].pos == p:
                        ch = str(k + 1)
                row.append(ch)
            rows.append(" ".join(row))
        return f"t={self.t}\n" + "\n".join(rows)


def _dist(a: Pos, b: Pos) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _adjacent(a: Pos, b: Pos) -> bool:
    return _dist(a, b) == 1


def _in_window(center: Pos, p: Pos) -> bool:
    h = VIEW // 2
    return abs(center[0] - p[0]) <= h and abs(center[1] - p[1]) <= h
