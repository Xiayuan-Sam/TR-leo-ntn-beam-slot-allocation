"""
Onboard Real-Time Solvers for LEO Regenerative NTN HD-FDD Beam-Slot Allocation.

Implements:
  1. `solve_naive_greedy`: Simple slot-by-slot greedy baseline (demonstrates why
     unstructured slot allocation suffers heavy HD-FDD guard-band fragmentation).
  2. `solve_cbh_alns`: Four-stage Coupled-Burst Heuristic + ALNS (Section 9.4):
       - Stage 1: DSATUR conflict-degree ordered common channel placement (SSB/SIB + PRACH)
       - Stage 2: Guard-band-aware Coupled DL-UL Burst Packing + single-side fill
       - Stage 3: Destroy-and-Repair ALNS local search within a millisecond budget
  3. `warm_start_repair`: Stage 4 Multi-Epoch Warm-Start Repair for fast dynamic
     re-optimization as LEO satellite elevation angles and guard bands drift.
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from ntn_geometry import INTERFERENCE_TOL, NTNScenario, fairness_credit
from milp_solver import solve_milp
from verifier import ScheduleSolution, VerificationReport, verify_schedule


class _ScheduleState:
    """Fast incremental constraint-tracking state for O(1) feasibility checks."""

    def __init__(self, sc: NTNScenario):
        self.sc = sc
        self.B = sc.num_beams
        self.T = sc.num_slots
        self.cfg = sc.config
        self.cyclic = sc.config.cyclic
        self.c_ack = sc.config.c_ack if sc.config.c_ack is not None else self.T

        self.x_dl = np.zeros((self.B, self.T), dtype=np.int8)
        self.x_ul = np.zeros((self.B, self.T), dtype=np.int8)
        self.d_pdsch = np.zeros((self.B, self.T), dtype=np.int8)
        self.u_pusch = np.zeros((self.B, self.T), dtype=np.int8)
        self.c_dl = np.zeros((self.B, self.T), dtype=np.int8)
        self.c_ul = np.zeros((self.B, self.T), dtype=np.int8)

        self.dl_cnt = np.zeros(self.T, dtype=np.int32)
        self.ul_cnt = np.zeros(self.T, dtype=np.int32)
        self.dl_int_cnt = np.zeros((self.B, self.T), dtype=np.int32)
        self.ul_int_cnt = np.zeros((self.B, self.T), dtype=np.int32)
        self.forbid_ul = np.zeros((self.B, self.T), dtype=np.int32)
        self.forbid_dl = np.zeros((self.B, self.T), dtype=np.int32)

        # Incremental C9 interference state (contiguous per-slot load vectors)
        self.w_dl = None if sc.interference_dl is None else np.ascontiguousarray(sc.interference_dl, dtype=np.float64)
        self.w_ul = None if sc.interference_ul is None else np.ascontiguousarray(sc.interference_ul, dtype=np.float64)
        self.w_dl_t = None if self.w_dl is None else np.ascontiguousarray(self.w_dl.T)
        self.w_ul_t = None if self.w_ul is None else np.ascontiguousarray(self.w_ul.T)
        self.dl_load = np.zeros((self.T, self.B), dtype=np.float64)
        self.ul_load = np.zeros((self.T, self.B), dtype=np.float64)
        self.dl_active: List[List[int]] = [[] for _ in range(self.T)]
        self.ul_active: List[List[int]] = [[] for _ in range(self.T)]
        self.lim_dl = self.cfg.interference_limit_dl + INTERFERENCE_TOL
        self.lim_ul = self.cfg.interference_limit_ul + INTERFERENCE_TOL

        # HARQ-ACK explicit assignment: ack_owner[b, t] = UL slot s or -1
        self.ack_owner = np.full((self.B, self.T), -1, dtype=np.int32)
        self.ack_load = np.zeros((self.B, self.T), dtype=np.int32)

        # Per-beam demand in integer slots needed to saturate D_b
        self.dl_slots_cap = np.array(
            [int(np.ceil(b.demand_dl_kbits / max(1e-9, b.rate_dl_mbps_slot))) for b in sc.beams],
            dtype=np.int32,
        )
        self.ul_slots_cap = np.array(
            [int(np.ceil(b.demand_ul_kbits / max(1e-9, b.rate_ul_mbps_slot))) for b in sc.beams],
            dtype=np.int32,
        )
        self.d_cnt = np.zeros(self.B, dtype=np.int32)
        self.u_cnt = np.zeros(self.B, dtype=np.int32)
        self.fair_bonus = sc.fairness_bonus

        # Precompute adjacency list and guard-band index lists
        self.adj: List[List[int]] = [[] for _ in range(self.B)]
        for i, j in sc.interference_edges:
            self.adj[i].append(j)
            self.adj[j].append(i)

        self.gb_list: List[List[int]] = [sorted(b.guard_band) for b in sc.beams]
        self.guard_offsets = [{d % self.T if self.cyclic else d for d in band} for band in self.gb_list]

    def clone(self) -> "_ScheduleState":
        st = _ScheduleState.__new__(_ScheduleState)
        st.sc = self.sc
        st.B, st.T, st.cfg, st.cyclic, st.c_ack = self.B, self.T, self.cfg, self.cyclic, self.c_ack
        st.x_dl = self.x_dl.copy()
        st.x_ul = self.x_ul.copy()
        st.d_pdsch = self.d_pdsch.copy()
        st.u_pusch = self.u_pusch.copy()
        st.c_dl = self.c_dl.copy()
        st.c_ul = self.c_ul.copy()
        st.dl_cnt = self.dl_cnt.copy()
        st.ul_cnt = self.ul_cnt.copy()
        st.dl_int_cnt = self.dl_int_cnt.copy()
        st.ul_int_cnt = self.ul_int_cnt.copy()
        st.forbid_ul = self.forbid_ul.copy()
        st.forbid_dl = self.forbid_dl.copy()
        st.w_dl = self.w_dl
        st.w_ul = self.w_ul
        st.w_dl_t = self.w_dl_t
        st.w_ul_t = self.w_ul_t
        st.dl_load = self.dl_load.copy()
        st.ul_load = self.ul_load.copy()
        st.dl_active = [act.copy() for act in self.dl_active]
        st.ul_active = [act.copy() for act in self.ul_active]
        st.lim_dl = self.lim_dl
        st.lim_ul = self.lim_ul
        st.ack_owner = self.ack_owner.copy()
        st.ack_load = self.ack_load.copy()
        st.dl_slots_cap = self.dl_slots_cap
        st.ul_slots_cap = self.ul_slots_cap
        st.d_cnt = self.d_cnt.copy()
        st.u_cnt = self.u_cnt.copy()
        st.fair_bonus = self.fair_bonus
        st.adj = self.adj
        st.gb_list = self.gb_list
        st.guard_offsets = self.guard_offsets
        return st

    def can_illum_dl(self, b: int, t: int) -> bool:
        if self.x_dl[b, t] == 1:
            return True
        if self.dl_cnt[t] >= self.cfg.m_dl or self.dl_int_cnt[b, t] != 0 or self.forbid_dl[b, t] != 0:
            return False
        if self.w_dl_t is None:
            return True
        load_t = self.dl_load[t]
        if load_t[b] > self.lim_dl:
            return False
        act = self.dl_active[t]
        return not act or bool((load_t[act] + self.w_dl_t[b, act] <= self.lim_dl).all())

    def can_illum_ul(self, b: int, s: int) -> bool:
        if self.x_ul[b, s] == 1:
            return True
        if self.ul_cnt[s] >= self.cfg.m_ul or self.ul_int_cnt[b, s] != 0 or self.forbid_ul[b, s] != 0:
            return False
        if self.w_ul_t is None:
            return True
        load_s = self.ul_load[s]
        if load_s[b] > self.lim_ul:
            return False
        act = self.ul_active[s]
        return not act or bool((load_s[act] + self.w_ul_t[b, act] <= self.lim_ul).all())

    def guard_conflict(self, b: int, t: int, s: int) -> bool:
        offset = (s - t) % self.T if self.cyclic else s - t
        return offset in self.guard_offsets[b]

    def slot_interference_allowed(self, slot: int, dl: bool) -> np.ndarray:
        """Return boolean mask over all beams that satisfy C9 if added to `slot`."""
        w, load_t, act, lim = (
            (self.w_dl, self.dl_load[slot], self.dl_active[slot], self.lim_dl) if dl else
            (self.w_ul, self.ul_load[slot], self.ul_active[slot], self.lim_ul)
        )
        if w is None:
            return np.ones(self.B, dtype=bool)
        ok = load_t <= lim
        if act:
            slack = lim - load_t[act]
            ok &= (w[act] <= slack[:, None]).all(axis=0)
        return ok

    def add_illum_dl(self, b: int, t: int) -> None:
        if self.x_dl[b, t] == 1:
            return
        self.x_dl[b, t] = 1
        self.dl_active[t].append(int(b))
        if self.w_dl_t is not None:
            self.dl_load[t] += self.w_dl_t[b]
        self.dl_cnt[t] += 1
        for nb in self.adj[b]:
            self.dl_int_cnt[nb, t] += 1
        T = self.T
        if self.cyclic:
            for d in self.gb_list[b]:
                self.forbid_ul[b, (t + d) % T] += 1
        else:
            for d in self.gb_list[b]:
                s = t + d
                if 0 <= s < T:
                    self.forbid_ul[b, s] += 1

    def remove_illum_dl(self, b: int, t: int) -> None:
        if self.x_dl[b, t] == 0:
            return
        self.x_dl[b, t] = 0
        act = self.dl_active[t]
        act.remove(int(b))
        if self.w_dl_t is not None:
            if act:
                np.sum(self.w_dl_t[act], axis=0, out=self.dl_load[t])
            else:
                self.dl_load[t].fill(0.0)
        self.dl_cnt[t] -= 1
        for nb in self.adj[b]:
            self.dl_int_cnt[nb, t] -= 1
        T = self.T
        if self.cyclic:
            for d in self.gb_list[b]:
                self.forbid_ul[b, (t + d) % T] -= 1
        else:
            for d in self.gb_list[b]:
                s = t + d
                if 0 <= s < T:
                    self.forbid_ul[b, s] -= 1

    def add_illum_ul(self, b: int, s: int) -> None:
        if self.x_ul[b, s] == 1:
            return
        self.x_ul[b, s] = 1
        self.ul_active[s].append(int(b))
        if self.w_ul_t is not None:
            self.ul_load[s] += self.w_ul_t[b]
        self.ul_cnt[s] += 1
        for nb in self.adj[b]:
            self.ul_int_cnt[nb, s] += 1
        T = self.T
        if self.cyclic:
            for d in self.gb_list[b]:
                self.forbid_dl[b, (s - d) % T] += 1
        else:
            for d in self.gb_list[b]:
                t = s - d
                if 0 <= t < T:
                    self.forbid_dl[b, t] += 1

    def remove_illum_ul(self, b: int, s: int) -> None:
        if self.x_ul[b, s] == 0:
            return
        self.x_ul[b, s] = 0
        act = self.ul_active[s]
        act.remove(int(b))
        if self.w_ul_t is not None:
            if act:
                np.sum(self.w_ul_t[act], axis=0, out=self.ul_load[s])
            else:
                self.ul_load[s].fill(0.0)
        self.ul_cnt[s] -= 1
        for nb in self.adj[b]:
            self.ul_int_cnt[nb, s] -= 1
        T = self.T
        if self.cyclic:
            for d in self.gb_list[b]:
                self.forbid_dl[b, (s - d) % T] -= 1
        else:
            for d in self.gb_list[b]:
                t = s - d
                if 0 <= t < T:
                    self.forbid_dl[b, t] -= 1

    def set_pdsch(self, b: int, t: int, ack_s: int) -> None:
        """Activate PDSCH at (b, t) with HARQ-ACK assigned to UL slot ack_s."""
        self.add_illum_dl(b, t)
        self.add_illum_ul(b, ack_s)
        if self.d_pdsch[b, t] == 0:
            self.d_pdsch[b, t] = 1
            self.d_cnt[b] += 1
            self.ack_owner[b, t] = ack_s
            self.ack_load[b, ack_s] += 1

    def unset_pdsch(self, b: int, t: int) -> None:
        if self.d_pdsch[b, t] == 1:
            self.d_pdsch[b, t] = 0
            self.d_cnt[b] -= 1
            s = int(self.ack_owner[b, t])
            if s >= 0:
                self.ack_load[b, s] -= 1
                self.ack_owner[b, t] = -1

    def set_pusch(self, b: int, s: int, dci_t: int) -> None:
        """Activate PUSCH at (b, s) scheduled by DL slot dci_t."""
        self.add_illum_ul(b, s)
        self.add_illum_dl(b, dci_t)
        if self.u_pusch[b, s] == 0:
            self.u_pusch[b, s] = 1
            self.u_cnt[b] += 1

    def unset_pusch(self, b: int, s: int) -> None:
        if self.u_pusch[b, s] == 1:
            self.u_pusch[b, s] = 0
            self.u_cnt[b] -= 1

    def marginal_dl_gain(self, b: int) -> float:
        return self.traffic_gain(b, 1, 0)

    def marginal_ul_gain(self, b: int) -> float:
        return self.traffic_gain(b, 0, 1)

    def traffic_gain(self, b: int, dl: int, ul: int) -> float:
        bm = self.sc.beams[b]
        gain = 0.0
        for extra, used, demand, rate, weight in (
            (dl, self.d_cnt[b], bm.demand_dl_kbits, bm.rate_dl_mbps_slot, bm.weight_dl),
            (ul, self.u_cnt[b], bm.demand_ul_kbits, bm.rate_ul_mbps_slot, bm.weight_ul),
        ):
            if extra and demand:
                cur = min(demand, rate * int(used))
                nxt = min(demand, rate * (int(used) + extra))
                gain += weight * (nxt - cur) + self.fair_bonus * (fairness_credit(nxt, demand) - fairness_credit(cur, demand))
        return gain

    def remaining_dl_slots(self, b: int) -> int:
        return max(0, int(self.dl_slots_cap[b] - self.d_cnt[b]))

    def remaining_ul_slots(self, b: int) -> int:
        return max(0, int(self.ul_slots_cap[b] - self.u_cnt[b]))

    def clear_beam_unicast(self, b: int) -> None:
        """Remove all unicast PDSCH/PUSCH and unused pure-control slots for beam b, keeping common channels."""
        for t in range(self.T):
            if self.d_pdsch[b, t] == 1:
                self.unset_pdsch(b, t)
            if self.u_pusch[b, t] == 1:
                self.unset_pusch(b, t)
        for t in range(self.T):
            if self.x_dl[b, t] == 1 and self.c_dl[b, t] == 0:
                self.remove_illum_dl(b, t)
            if self.x_ul[b, t] == 1 and self.c_ul[b, t] == 0:
                self.remove_illum_ul(b, t)

    def prune_unused_control(self, b: int) -> None:
        """Remove illuminated pure-control slots that are not required by any PUSCH/PDSCH."""
        # First check pure UL slots (not common, not PUSCH, ack_load == 0)
        for s in range(self.T):
            if self.x_ul[b, s] == 1 and self.c_ul[b, s] == 0 and self.u_pusch[b, s] == 0 and self.ack_load[b, s] == 0:
                self.remove_illum_ul(b, s)

        # Check pure DL slots: can be removed if every active PUSCH still has >= 1 other active DL in w_dci[s]
        active_u = [int(s) for s in np.flatnonzero(self.u_pusch[b])]
        dci_count = {s: sum(1 for t in self.sc.w_dci[s] if self.x_dl[b, t] == 1) for s in active_u}
        # Reverse map t -> list of active UL slots s whose w_dci[s] contains t
        for t in range(self.T):
            if self.x_dl[b, t] == 1 and self.c_dl[b, t] == 0 and self.d_pdsch[b, t] == 0:
                # Check if removing t leaves any active PUSCH with 0 DCI slots
                can_drop = True
                affected = []
                for s in active_u:
                    if t in self.sc.w_dci[s]:
                        if dci_count[s] <= 1:
                            can_drop = False
                            break
                        affected.append(s)
                if can_drop:
                    self.remove_illum_dl(b, t)
                    for s in affected:
                        dci_count[s] -= 1

    def objective(self) -> float:
        val = 0.0
        for b in range(self.B):
            bm = self.sc.beams[b]
            q_dl = min(bm.demand_dl_kbits, bm.rate_dl_mbps_slot * float(self.d_cnt[b]))
            q_ul = min(bm.demand_ul_kbits, bm.rate_ul_mbps_slot * float(self.u_cnt[b]))
            val += bm.weight_dl * q_dl + bm.weight_ul * q_ul
            val += self.fair_bonus * (fairness_credit(q_dl, bm.demand_dl_kbits) + fairness_credit(q_ul, bm.demand_ul_kbits))
        val -= self.cfg.lambda_energy * float(self.x_dl.sum() + self.x_ul.sum())
        return val

    def to_solution(self, name: str, elapsed_s: float, alns_iterations: int = 0, *,
                    ack_certificate: bool = False) -> ScheduleSolution:
        return ScheduleSolution(
            name=name,
            x_dl=self.x_dl.copy(),
            x_ul=self.x_ul.copy(),
            d_pdsch=self.d_pdsch.copy(),
            u_pusch=self.u_pusch.copy(),
            c_dl=self.c_dl.copy(),
            c_ul=self.c_ul.copy(),
            solve_time_s=elapsed_s,
            status="HEURISTIC_OK",
            alns_iterations=alns_iterations,
            ack_slots=self.ack_owner.copy() if ack_certificate else None,
        )


def _place_common_channels(st: _ScheduleState, rng: np.random.Generator) -> bool:
    """
    Stage 1: DSATUR-ordered placement of SSB/SIB (c_dl) and PRACH (c_ul).
    Places harder beams (more interference neighbors + wider guard band) first.
    """
    sc = st.sc
    order = sorted(
        range(st.B),
        key=lambda b: (len(st.adj[b]) * 3 + len(st.gb_list[b]), -sc.beams[b].elev_deg),
        reverse=True,
    )

    for b in order:
        if sc.config.paired_common_channels and sc.config.n_dl_com:
            if st.c_dl[b].any() and st.c_ul[b].any():
                continue
            delay = sc.prach_delay_slots(b)
            max_ssb = max(0, min(sc.ssb_window_slots, st.T - delay))
            if max_ssb == 0:
                return False
            dl_ok = ((st.dl_cnt[:max_ssb] < st.cfg.m_dl) & (st.dl_int_cnt[b, :max_ssb] == 0)
                     & (st.forbid_dl[b, :max_ssb] == 0))
            if st.w_dl_t is not None:
                dl_ok &= st.dl_load[:max_ssb, b] <= st.lim_dl
            ssb_cands = np.flatnonzero(dl_ok)
            if not len(ssb_cands):
                return False
            dl_key = st.dl_load[ssb_cands, b] * 100.0 + st.dl_cnt[ssb_cands] * 0.5 + rng.random(len(ssb_cands)) * 0.01
            ssb_sorted = ssb_cands[np.argsort(dl_key)]

            ul_ok = ((st.ul_cnt[delay:] < st.cfg.m_ul) & (st.ul_int_cnt[b, delay:] == 0)
                     & (st.forbid_ul[b, delay:] == 0))
            if st.w_ul_t is not None:
                ul_ok &= st.ul_load[delay:, b] <= st.lim_ul
            ul_cands = np.flatnonzero(ul_ok) + delay
            if not len(ul_cands):
                return False
            ul_key = st.ul_load[ul_cands, b] * 100.0 + st.ul_cnt[ul_cands] * 0.5 + rng.random(len(ul_cands)) * 0.01
            ul_sorted = ul_cands[np.argsort(ul_key)]

            valid_ul: List[int] = []
            ul_idx = 0
            for t in ssb_sorted.tolist():
                if not st.can_illum_dl(b, t):
                    continue
                s = next((u for u in valid_ul if u - t >= delay and not st.guard_conflict(b, t, u)), None)
                while s is None and ul_idx < len(ul_sorted):
                    u_cand = int(ul_sorted[ul_idx])
                    ul_idx += 1
                    if st.can_illum_ul(b, u_cand):
                        valid_ul.append(u_cand)
                        if u_cand - t >= delay and not st.guard_conflict(b, t, u_cand):
                            s = u_cand
                if s is not None:
                    st.add_illum_dl(b, t)
                    st.add_illum_ul(b, s)
                    st.c_dl[b, t] = st.c_ul[b, s] = 1
                    break
            else:
                return False
            continue
        # Place DL common slots (SSB/SIB)
        need_dl = sc.config.n_dl_com - int(st.c_dl[b].sum())
        if need_dl > 0:
            # Prefer slots with lowest current DL load (balances active beams across T)
            cands = [t for t in range(st.T) if st.c_dl[b, t] == 0 and st.d_pdsch[b, t] == 0 and st.can_illum_dl(b, t)]
            cands.sort(key=lambda t: (int(st.dl_cnt[t]), float(rng.random())))
            if len(cands) < need_dl:
                return False
            for t in cands[:need_dl]:
                st.add_illum_dl(b, t)
                st.c_dl[b, t] = 1

        # Place UL common slots (PRACH)
        need_ul = sc.config.n_ul_com - int(st.c_ul[b].sum())
        if need_ul > 0:
            # Prefer slots right in w_ack of beam's existing DL common slot (reuses slot for future control too)
            cands = [s for s in range(st.T) if st.c_ul[b, s] == 0 and st.u_pusch[b, s] == 0 and st.can_illum_ul(b, s)]
            cands.sort(key=lambda s: (int(st.ul_cnt[s]), float(rng.random())))
            if len(cands) < need_ul:
                return False
            for s in cands[:need_ul]:
                st.add_illum_ul(b, s)
                st.c_ul[b, s] = 1

    return True


def _common_channel_state(sc: NTNScenario, rng: np.random.Generator) -> _ScheduleState:
    """Build a complete common-channel allocation, retrying with a common-only MILP."""
    st = _ScheduleState(sc)
    if _place_common_channels(st, rng):
        return st

    common_sc = replace(sc, beams=[replace(b, demand_dl_kbits=0, demand_ul_kbits=0) for b in sc.beams])
    common = solve_milp(common_sc, time_limit_s=5.0)
    if common.status.startswith("FAILED") or not verify_schedule(common_sc, common).feasible:
        raise RuntimeError(f"Could not place all common-channel slots. {common.status}")

    st = _ScheduleState(sc)
    for b in range(st.B):
        for t in np.flatnonzero(common.c_dl[b]):
            st.add_illum_dl(b, int(t))
            st.c_dl[b, t] = 1
        for s in np.flatnonzero(common.c_ul[b]):
            st.add_illum_ul(b, int(s))
            st.c_ul[b, s] = 1
    return st


def _find_best_ack_slot(st: _ScheduleState, b: int, t: int, allow_new: bool = True) -> int:
    """Find best UL slot s in w_ack[t] with remaining HARQ-ACK capacity."""
    # Prefer already-illuminated UL slots first (same-cycle first to reduce exit drain, then highest load).
    best_existing = -1
    best_key = (-1, -1)
    x_ul_b = st.x_ul[b]
    ack_b = st.ack_load[b]
    c_ack = st.c_ack
    for s in st.sc.w_ack[t]:
        if x_ul_b[s] == 1 and ack_b[s] < c_ack:
            key = (1 if s > t else 0, int(ack_b[s]))
            if key > best_key:
                best_key = key
                best_existing = s
    if best_existing >= 0 or not allow_new:
        return best_existing

    # Otherwise pick a new feasible UL slot minimizing C9 interference cost and UL slot occupancy.
    best_new = -1
    best_score = 1e18
    w_ul_t = st.w_ul_t
    lim_ul = st.lim_ul
    m_ul = st.cfg.m_ul
    ul_cnt = st.ul_cnt
    ul_int_b = st.ul_int_cnt[b]
    forbid_b = st.forbid_ul[b]
    ul_load = st.ul_load
    ul_active = st.ul_active
    w_row = None if w_ul_t is None else w_ul_t[b]
    for s in st.sc.w_ack[t]:
        if ul_cnt[s] >= m_ul or ul_int_b[s] != 0 or forbid_b[s] != 0 or ack_b[s] >= c_ack:
            continue
        if st.guard_conflict(b, t, s):
            continue
        if w_row is not None:
            l_sb = ul_load[s, b]
            if l_sb > lim_ul:
                continue
            act = ul_active[s]
            if act:
                out = w_row[act]
                if not (ul_load[s, act] + out <= lim_ul).all():
                    continue
                icost = float(l_sb + out.sum())
            else:
                icost = 0.0
            sc_val = icost * 100.0 + int(ul_cnt[s]) - (0.5 if s > t else 0.0)
        else:
            sc_val = float(ul_cnt[s]) - (0.5 if s > t else 0.0)
        if sc_val < best_score:
            best_score = sc_val
            best_new = s
    return best_new


def _find_best_dci_slot(st: _ScheduleState, b: int, s: int, allow_new: bool = True) -> int:
    """Find best DL slot t in w_dci[s] to schedule PUSCH at s."""
    x_dl_b = st.x_dl[b]
    best_existing = -1
    for t in st.sc.w_dci[s]:
        if x_dl_b[t] == 1:
            if t < s:
                return t
            best_existing = t
    if best_existing >= 0 or not allow_new:
        return best_existing

    best_new = -1
    best_score = 1e18
    w_dl_t = st.w_dl_t
    lim_dl = st.lim_dl
    m_dl = st.cfg.m_dl
    dl_cnt = st.dl_cnt
    dl_int_b = st.dl_int_cnt[b]
    forbid_b = st.forbid_dl[b]
    dl_load = st.dl_load
    dl_active = st.dl_active
    w_row = None if w_dl_t is None else w_dl_t[b]
    for t in st.sc.w_dci[s]:
        if dl_cnt[t] >= m_dl or dl_int_b[t] != 0 or forbid_b[t] != 0:
            continue
        if st.guard_conflict(b, t, s):
            continue
        if w_row is not None:
            l_tb = dl_load[t, b]
            if l_tb > lim_dl:
                continue
            act = dl_active[t]
            if act:
                out = w_row[act]
                if not (dl_load[t, act] + out <= lim_dl).all():
                    continue
                icost = float(l_tb + out.sum())
            else:
                icost = 0.0
            sc_val = icost * 100.0 + int(dl_cnt[t]) - (0.5 if t < s else 0.0)
        else:
            sc_val = float(dl_cnt[t]) - (0.5 if t < s else 0.0)
        if sc_val < best_score:
            best_score = sc_val
            best_new = t
    return best_new


def _find_best_coupled_burst_move(
    st: _ScheduleState,
    b: int,
    max_burst_len: int = 12,
    rng: Optional[np.random.Generator] = None,
    deadline: Optional[float] = None,
    score_fn=None,
) -> tuple[Optional[Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]], bool]:
    """Enumerate coupled DL/UL burst candidates for beam b and return (best_move, expired).

    The enumeration is shared by the CBH construction and the Lagrangian primal recovery.
    Custom score_fn permits dual-price/fractional-LP scoring without duplicating the
    burst feasibility and ACK/DCI matching logic.
    """
    sc = st.sc
    T = st.T
    k_shift = sc.k_offset_slots + sc.valid_k1[0]
    need_dl = st.remaining_dl_slots(b)
    need_ul = st.remaining_ul_slots(b)
    target_dl = min(need_dl, max_burst_len, T) if st.c_ack else 0
    target_ul = min(need_ul, max_burst_len, T)
    best_move = None
    best_score = -1e18 if score_fn is not None else -1.0

    for t0 in range(T):
        if deadline is not None and time.perf_counter() >= deadline:
            return None, True
        dl_block: List[int] = []
        if target_dl > 0:
            for offset in range(target_dl):
                t = (t0 + offset) % T if st.cyclic else t0 + offset
                if t >= T:
                    break
                if st.c_dl[b, t] == 0 and st.d_pdsch[b, t] == 0 and st.can_illum_dl(b, t):
                    dl_block.append(t)
                else:
                    break

        ul_block: List[int] = []
        s0 = (t0 + k_shift) % T if st.cyclic else t0 + k_shift
        ul_needed_for_ack = int(np.ceil(len(dl_block) / st.c_ack)) if dl_block else 0
        ul_target = max(target_ul, ul_needed_for_ack)
        if ul_target > 0 and s0 < T:
            for offset in range(ul_target):
                s = (s0 + offset) % T if st.cyclic else s0 + offset
                if s >= T:
                    break
                if not st.can_illum_ul(b, s):
                    break
                if any(st.guard_conflict(b, t, s) for t in dl_block):
                    break
                ul_block.append(s)

        usable_dl: List[Tuple[int, int]] = []
        temp_ack_cap: Dict[int, int] = {}
        ul_block_set = set(ul_block)
        for t in dl_block:
            chosen_s = -1
            for s in sc.w_ack[t]:
                if s in ul_block_set or st.x_ul[b, s] == 1:
                    rem = st.c_ack - int(st.ack_load[b, s]) - temp_ack_cap.get(s, 0)
                    if rem > 0:
                        chosen_s = s
                        break
            if chosen_s >= 0:
                usable_dl.append((t, chosen_s))
                temp_ack_cap[chosen_s] = temp_ack_cap.get(chosen_s, 0) + 1

        usable_dl_set = {t for t, _ in usable_dl}
        usable_ul: List[Tuple[int, int]] = []
        for s in ul_block:
            if len(usable_ul) >= target_ul:
                break
            if st.c_ul[b, s] == 1 or st.u_pusch[b, s] == 1:
                continue
            dci_t = -1
            for t in sc.w_dci[s]:
                if t in usable_dl_set or st.x_dl[b, t] == 1:
                    dci_t = t
                    break
            if dci_t >= 0:
                usable_ul.append((s, dci_t))

        if not usable_dl and not usable_ul:
            continue

        total_gain = st.traffic_gain(b, len(usable_dl), len(usable_ul))
        if score_fn is None:
            if total_gain <= 1e-6:
                continue
            new_dl = sum(1 for t, _ in usable_dl if st.x_dl[b, t] == 0)
            used_ul_set = {s for _, s in usable_dl} | {s for s, _ in usable_ul}
            new_ul = sum(1 for s in used_ul_set if st.x_ul[b, s] == 0)
            congestion = (
                sum(int(st.dl_cnt[t]) for t, _ in usable_dl)
                + sum(int(st.ul_cnt[s]) for s in used_ul_set)
            )
            burst_len = len(usable_dl) + len(usable_ul)
            noise = 0.0 if rng is None else float(rng.uniform(0.0, 1e-3))
            score = (total_gain * (1.0 + 0.08 * burst_len)) / (1.0 + new_dl + new_ul + 0.15 * congestion) + noise
        else:
            score = float(score_fn(usable_dl, usable_ul))
        if score > best_score:
            best_score = score
            best_move = (usable_dl, usable_ul)
    return best_move, False


def _pack_coupled_bursts_for_beam(
    st: _ScheduleState,
    b: int,
    max_burst_len: int = 12,
    rng: Optional[np.random.Generator] = None,
    deadline: Optional[float] = None,
) -> bool:
    """
    Stage 2 core: Pack contiguous DL bursts paired with contiguous UL bursts
    right after K_offset + k_min, amortizing HD-FDD guard bands across whole blocks.
    """
    while st.remaining_dl_slots(b) > 0 or st.remaining_ul_slots(b) > 0:
        best_move, expired = _find_best_coupled_burst_move(
            st, b, max_burst_len=max_burst_len, rng=rng, deadline=deadline)
        if expired:
            return False
        if best_move is None:
            break
        usable_dl, usable_ul = best_move
        for t, ack_s in usable_dl:
            st.set_pdsch(b, t, ack_s)
        for s, dci_t in usable_ul:
            st.set_pusch(b, s, dci_t)

    # Single-side cleanup pass: fill any remaining DL or UL slots using single-anchor control slots
    _fill_remaining_single_side(st, b)
    st.prune_unused_control(b)
    return True

def _fill_remaining_single_side(st: _ScheduleState, b: int, demand_fraction: float = 1.0) -> None:
    """Fill remaining single-direction DL or UL demand for beam b with minimal control overhead."""
    beam = st.sc.beams[b]
    dl_target = int(np.ceil(demand_fraction * beam.demand_dl_kbits / max(1e-9, beam.rate_dl_mbps_slot)))
    ul_target = int(np.ceil(demand_fraction * beam.demand_ul_kbits / max(1e-9, beam.rate_ul_mbps_slot)))
    # Remaining DL
    if st.c_ack and st.d_cnt[b] < dl_target:
        for t in range(st.T):
            if st.d_cnt[b] >= dl_target:
                break
            if st.c_dl[b, t] == 0 and st.d_pdsch[b, t] == 0 and st.can_illum_dl(b, t):
                ack_s = _find_best_ack_slot(st, b, t, allow_new=True)
                if ack_s >= 0:
                    st.set_pdsch(b, t, ack_s)

    # Remaining UL
    if st.u_cnt[b] < ul_target:
        for s in range(st.T):
            if st.u_cnt[b] >= ul_target:
                break
            if st.c_ul[b, s] == 0 and st.u_pusch[b, s] == 0 and st.can_illum_ul(b, s):
                dci_t = _find_best_dci_slot(st, b, s, allow_new=True)
                if dci_t >= 0:
                    st.set_pusch(b, s, dci_t)


def _fill_greedy_slots(st: _ScheduleState, dl_caps: np.ndarray, ul_caps: np.ndarray,
                       targets: np.ndarray | None = None) -> None:
    def delivered(b: int) -> float:
        beam = st.sc.beams[b]
        return (min(beam.demand_dl_kbits, st.d_cnt[b] * beam.rate_dl_mbps_slot)
                + min(beam.demand_ul_kbits, st.u_cnt[b] * beam.rate_ul_mbps_slot))

    def needs_service(b: int) -> bool:
        return targets is None or delivered(b) < targets[b] - 1e-7

    def priority(b: int) -> float:
        return -delivered(b) / targets[b] if targets is not None else 0.0

    # Slot-by-slot DL then UL greedy
    for t in range(st.T):
        # Rank beams by marginal DL gain
        cands = [
            b for b in range(st.B)
            if st.d_cnt[b] < dl_caps[b] and needs_service(b)
            and st.c_dl[b, t] == 0 and st.d_pdsch[b, t] == 0
            and st.can_illum_dl(b, t)
        ]
        cands.sort(key=lambda b: (priority(b), st.marginal_dl_gain(b), st.remaining_dl_slots(b)), reverse=True)
        for b in cands:
            if not st.can_illum_dl(b, t):
                continue
            ack_s = _find_best_ack_slot(st, b, t, allow_new=True)
            if ack_s >= 0:
                st.set_pdsch(b, t, ack_s)

    for s in range(st.T):
        cands = [
            b for b in range(st.B)
            if st.u_cnt[b] < ul_caps[b] and needs_service(b)
            and st.c_ul[b, s] == 0 and st.u_pusch[b, s] == 0
            and st.can_illum_ul(b, s)
        ]
        cands.sort(key=lambda b: (priority(b), st.marginal_ul_gain(b), st.remaining_ul_slots(b)), reverse=True)
        for b in cands:
            if not st.can_illum_ul(b, s):
                continue
            dci_t = _find_best_dci_slot(st, b, s, allow_new=True)
            if dci_t >= 0:
                st.set_pusch(b, s, dci_t)


def solve_naive_greedy(sc: NTNScenario, seed: int = 42) -> ScheduleSolution:
    """Fill slots in order using the current marginal traffic objective."""
    t0 = time.perf_counter()
    st = _common_channel_state(sc, np.random.default_rng(seed))
    _fill_greedy_slots(st, st.dl_slots_cap, st.ul_slots_cap)
    for b in range(st.B):
        st.prune_unused_control(b)
    return st.to_solution("Naive Slot-Greedy", time.perf_counter() - t0)


def _fill_interleaved_slots(st: _ScheduleState, demands: np.ndarray, rates: np.ndarray,
                            caps: np.ndarray, full_caps: np.ndarray, targets: np.ndarray | None,
                            uplink_first: bool, *, interference_margin: bool = False,
                            allow_new_anchor: bool = True,
                            deadline: float = float("inf")) -> bool:
    direction_order = (1, 0) if uplink_first else (0, 1)
    if interference_margin:
        max_m = max(1, st.cfg.m_dl, st.cfg.m_ul)
        act_w = np.empty((max_m, st.B), dtype=np.float64)
        act_idx = np.empty(max_m, dtype=np.intp)
        beta = 5.0
        base = 0.005
        reuse_pen = 1.0
        for slot in range(st.T):
            if time.perf_counter() >= deadline:
                return False
            for direction in direction_order:
                if direction == 0:
                    illumination, common, data, used = st.x_dl, st.c_dl, st.d_pdsch, st.d_cnt
                    cnt_arr, m_cap, int_cnt, forbid = st.dl_cnt, st.cfg.m_dl, st.dl_int_cnt, st.forbid_dl
                    weights, load_t, act_list = st.w_dl, st.dl_load[slot], st.dl_active[slot]
                    lim, lim_tol = st.cfg.interference_limit_dl, st.lim_dl
                    find_anchor, place = _find_best_ack_slot, st.set_pdsch
                else:
                    illumination, common, data, used = st.x_ul, st.c_ul, st.u_pusch, st.u_cnt
                    cnt_arr, m_cap, int_cnt, forbid = st.ul_cnt, st.cfg.m_ul, st.ul_int_cnt, st.forbid_ul
                    weights, load_t, act_list = st.w_ul, st.ul_load[slot], st.ul_active[slot]
                    lim, lim_tol = st.cfg.interference_limit_ul, st.lim_ul
                    find_anchor, place = _find_best_dci_slot, st.set_pusch

                need_mask = (used < caps[:, direction]) & (common[:, slot] == 0) & (data[:, slot] == 0)
                if targets is not None:
                    delivered = np.minimum(demands, np.column_stack((st.d_cnt, st.u_cnt)) * rates).sum(axis=1)
                    need_mask &= delivered < targets - 1e-7

                # First utilize already-illuminated beams (e.g., pure control anchors) with zero extra interference.
                for b in np.flatnonzero(need_mask & (illumination[:, slot] == 1)).tolist():
                    anchor = find_anchor(st, b, slot, allow_new=allow_new_anchor)
                    if anchor >= 0:
                        place(b, slot, anchor)

                if cnt_arr[slot] >= m_cap:
                    continue

                avail = need_mask & (illumination[:, slot] == 0) & (int_cnt[:, slot] == 0) & (forbid[:, slot] == 0)
                if weights is not None:
                    avail &= load_t <= lim_tol
                k = len(act_list)
                if weights is not None and k:
                    act_idx[:k] = act_list
                    act_w[:k] = weights[act_idx[:k]]
                    avail &= (act_w[:k] <= (lim_tol - load_t[act_idx[:k]])[:, None]).all(axis=0)
                candidates = np.flatnonzero(avail)
                if not len(candidates):
                    continue

                rate_c = rates[candidates, direction]
                gain_c = np.minimum(rate_c, demands[candidates, direction] - rate_c * used[candidates])
                if targets is None:
                    if direction == 0:
                        window = np.ix_(candidates, st.sc.w_ack[slot])
                        reuse_c = ((st.x_ul[window] == 1) & (st.ack_load[window] < st.c_ack)).any(axis=1)
                    else:
                        window = np.ix_(candidates, st.sc.w_dci[slot])
                        reuse_c = (st.x_dl[window] == 1).any(axis=1)
                    if not allow_new_anchor:
                        candidates = candidates[reuse_c]
                        gain_c = gain_c[reuse_c]
                        if not len(candidates):
                            continue
                        eff_gain = gain_c
                    else:
                        eff_gain = gain_c / (1.0 + reuse_pen * (~reuse_c))
                else:
                    urgency = np.maximum(0.05, 1.0 - delivered[candidates] / targets[candidates])
                    eff_gain = gain_c * (urgency ** 2)

                inv_lim = beta / max(1e-9, lim)
                while len(candidates) and cnt_arr[slot] < m_cap:
                    if weights is not None and k:
                        w_act = np.exp(inv_lim * load_t[act_idx[:k]])
                        out_all = w_act @ act_w[:k]
                        lc = load_t[candidates]
                        scores = eff_gain / (base + out_all[candidates] + lc * np.exp(inv_lim * lc))
                    else:
                        scores = eff_gain
                    pick = int(np.argmax(scores))
                    b = int(candidates[pick])
                    anchor = find_anchor(st, b, slot, allow_new=allow_new_anchor)
                    if anchor >= 0:
                        place(b, slot, anchor)
                        if weights is not None:
                            act_idx[k] = b
                            act_w[k] = weights[b]
                            k += 1
                        keep = np.ones(len(candidates), dtype=bool)
                        keep[pick] = False
                        keep &= int_cnt[candidates, slot] == 0
                        if weights is not None:
                            keep &= load_t[candidates] <= lim_tol
                            all_ok = (act_w[:k] <= (lim_tol - load_t[act_idx[:k]])[:, None]).all(axis=0)
                            keep &= all_ok[candidates]
                        candidates = candidates[keep]
                        eff_gain = eff_gain[keep]
                    else:
                        candidates = np.delete(candidates, pick)
                        eff_gain = np.delete(eff_gain, pick)
        return True

    for slot in range(st.T):
        if time.perf_counter() >= deadline:
            return False
        for direction in direction_order:
            if direction == 0:
                illumination, common, data, used = st.x_dl, st.c_dl, st.d_pdsch, st.d_cnt
                spare = st.dl_cnt[slot] < st.cfg.m_dl
                clear = ((st.dl_int_cnt[:, slot] == 0) & (st.forbid_dl[:, slot] == 0)
                         & st.slot_interference_allowed(slot, dl=True))
                can_illuminate, find_anchor, place = st.can_illum_dl, _find_best_ack_slot, st.set_pdsch
            else:
                illumination, common, data, used = st.x_ul, st.c_ul, st.u_pusch, st.u_cnt
                spare = st.ul_cnt[slot] < st.cfg.m_ul
                clear = ((st.ul_int_cnt[:, slot] == 0) & (st.forbid_ul[:, slot] == 0)
                         & st.slot_interference_allowed(slot, dl=False))
                can_illuminate, find_anchor, place = st.can_illum_ul, _find_best_dci_slot, st.set_pusch
            active = illumination[:, slot] == 1
            eligible = (used < caps[:, direction]) & (common[:, slot] == 0) & (data[:, slot] == 0)
            eligible &= active | (spare & clear)
            if targets is not None:
                delivered = np.minimum(demands, np.column_stack((st.d_cnt, st.u_cnt)) * rates).sum(axis=1)
                eligible &= delivered < targets - 1e-7
            candidates = np.flatnonzero(eligible)
            if not len(candidates):
                continue

            rate = rates[candidates, direction]
            gain = np.minimum(rate, demands[candidates, direction] - rate * used[candidates])
            if targets is None:
                if direction == 0:
                    window = np.ix_(candidates, st.sc.w_ack[slot])
                    reuse = np.any((st.x_ul[window] == 1) & (st.ack_load[window] < st.c_ack), axis=1)
                else:
                    window = np.ix_(candidates, st.sc.w_dci[slot])
                    reuse = np.any(st.x_dl[window] == 1, axis=1)
                cost = 1 + 0.65 * ~reuse + 0.65 * ~active[candidates]
                gain /= cost
                priority = np.zeros(len(candidates))
            else:
                priority = -delivered[candidates] / targets[candidates]
            remaining = full_caps[candidates, direction] - used[candidates]
            order = np.lexsort((candidates, -remaining, -gain, -priority))
            for b in candidates[order]:
                if can_illuminate(b, slot):
                    anchor = find_anchor(st, b, slot, allow_new=allow_new_anchor)
                    if anchor >= 0:
                        place(b, slot, anchor)
    return True


def _service_quota_arrays(sc: NTNScenario, ratio: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (demands, rates, per-beam targets, reserve slot caps) shared by quota solvers."""
    if not 0 <= ratio <= 1:
        raise ValueError("The minimum beam service ratio must be in [0, 1].")
    demands = np.asarray([(b.demand_dl_kbits, b.demand_ul_kbits) for b in sc.beams], dtype=float).reshape(-1, 2)
    rates = np.asarray([(b.rate_dl_mbps_slot, b.rate_ul_mbps_slot) for b in sc.beams], dtype=float).reshape(-1, 2)
    targets = ratio * demands.sum(axis=1)
    reserve = np.ceil(ratio * demands / np.maximum(1e-9, rates))
    return demands, rates, targets, reserve


def solve_min_service_greedy(sc: NTNScenario, ratio: float, seed: int = 42, *,
                             interleave: bool = False, uplink_first: bool = False) -> ScheduleSolution:
    """Reserve service for each beam, then fill residual resources by marginal goodput."""
    t0 = time.perf_counter()
    sc = replace(sc, config=replace(sc.config, fairness_weight=0))
    st = _common_channel_state(sc, np.random.default_rng(seed))
    demands, rates, targets, reserve = _service_quota_arrays(sc, ratio)
    full = np.column_stack((st.dl_slots_cap, st.ul_slots_cap))
    for caps, floor in ((reserve, targets), (full, targets), (full, None)):
        if interleave:
            _fill_interleaved_slots(st, demands, rates, caps, full, floor, uplink_first)
        else:
            _fill_greedy_slots(st, caps[:, 0], caps[:, 1], floor)
    for b in range(st.B):
        st.prune_unused_control(b)
    name = "Interleaved service greedy" if interleave else "Per-beam service greedy"
    return st.to_solution(name, time.perf_counter() - t0)


def solve_cbh_alns(
    sc: NTNScenario,
    alns_budget_ms: float = 80.0,
    max_burst_len: int = 12,
    seed: int = 42,
    *,
    fair_seed: bool = True,
) -> ScheduleSolution:
    """
    Construct a feasible seed, then spend up to alns_budget_ms on local search.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    st = _common_channel_state(sc, rng)

    # Stage 2: Order beams by urgency (high weighted rate * demand, constrained elevation first)
    beam_order = sorted(
        range(st.B),
        key=lambda b: (
            sc.beams[b].weight_dl * sc.beams[b].rate_dl_mbps_slot
            + sc.beams[b].weight_ul * sc.beams[b].rate_ul_mbps_slot,
            len(st.adj[b]),
        ),
        reverse=True,
    )
    if fair_seed and st.fair_bonus:
        for demand_fraction in (0.25, 0.50):
            for b in beam_order:
                _fill_remaining_single_side(st, b, demand_fraction)
    for b in beam_order:
        _pack_coupled_bursts_for_beam(st, b, max_burst_len=max_burst_len, rng=None)

    best_st = st.clone()
    best_obj = best_st.objective()

    # Stage 3: ALNS Destroy-and-Repair within millisecond budget
    cur_st = best_st.clone()
    iterations = 0
    deadline = time.perf_counter() + alns_budget_ms / 1000.0
    while time.perf_counter() < deadline:
        # Identify unsatisfied bottleneck beams
        unmet = [
            b for b in range(st.B)
            if cur_st.remaining_dl_slots(b) > 0 or cur_st.remaining_ul_slots(b) > 0
        ]
        if not unmet:
            break

        cand_st = cur_st.clone()
        # Destroy: pick 1 bottleneck beam + 1-2 of its interfering neighbors (or random beams)
        pivot = int(rng.choice(unmet))
        destroy_set = [pivot]
        neighbors = list(cand_st.adj[pivot])
        if neighbors:
            k_nb = min(len(neighbors), int(rng.integers(1, 3)))
            destroy_set.extend(int(x) for x in rng.choice(neighbors, size=k_nb, replace=False))
        else:
            other = int(rng.integers(0, st.B))
            if other != pivot:
                destroy_set.append(other)

        for b in destroy_set:
            cand_st.clear_beam_unicast(b)

        # Repair: prioritize the bottleneck beam first, then neighbors in random/gain order
        repair_order = [pivot] + [b for b in destroy_set if b != pivot]
        burst_l = int(rng.choice([6, 8, 12, 16]))
        if not all(_pack_coupled_bursts_for_beam(cand_st, b, max_burst_len=burst_l, rng=rng, deadline=deadline)
                   for b in repair_order):
            break

        # Also try to top up any other unmet beams that may have gained free space
        for b in unmet:
            if time.perf_counter() >= deadline:
                break
            if b not in destroy_set and (cand_st.remaining_dl_slots(b) > 0 or cand_st.remaining_ul_slots(b) > 0):
                _fill_remaining_single_side(cand_st, b)
                cand_st.prune_unused_control(b)

        cand_obj = cand_st.objective()
        iterations += 1
        if cand_obj > best_obj + 1e-6:
            best_obj = cand_obj
            best_st = cand_st.clone()
            cur_st = cand_st
        elif cand_obj >= cur_st.objective() - 1e-3:
            cur_st = cand_st

    return best_st.to_solution("CBH-ALNS", time.perf_counter() - t0, iterations)


def solve_hybrid(sc: NTNScenario, neighborhood_time_s: float = 2.0, seed: int = 42) -> ScheduleSolution:
    """Reoptimize a few coupled beams starting from the better of greedy and fair CBH."""
    t0 = time.perf_counter()
    candidates = (solve_naive_greedy(sc, seed=seed), solve_cbh_alns(sc, alns_budget_ms=0, seed=seed))
    reports = [verify_schedule(sc, sol) for sol in candidates]
    feasible = [(sol, rep) for sol, rep in zip(candidates, reports) if rep.feasible]
    if not feasible:
        raise RuntimeError(f"No feasible incumbent for neighborhood search: {[rep.violations for rep in reports]}")
    initial, _ = max(feasible, key=lambda item: item[1].objective)
    if neighborhood_time_s <= 0:
        return replace(initial, name="Greedy/CBH portfolio", solve_time_s=time.perf_counter() - t0)
    result = reoptimize_neighborhood(sc, initial, neighborhood_time_s)
    return replace(result, solve_time_s=time.perf_counter() - t0)


def reoptimize_neighborhood(
    sc: NTNScenario, initial: ScheduleSolution, time_limit_s: float = 2.0, *, freeze_common_slots: bool = False,
    mip_rel_gap: float = 1e-3,
) -> ScheduleSolution:
    """Optimize the bottleneck neighborhood selected from a verified incumbent."""
    t0 = time.perf_counter()
    if time_limit_s <= 0:
        raise ValueError("Neighborhood time limit must be positive.")
    initial_report = verify_schedule(sc, initial)
    if not initial_report.feasible:
        raise ValueError(f"Neighborhood search requires a feasible incumbent: {initial_report.violations}")

    def satisfaction(b: int) -> float:
        beam = sc.beams[b]
        return min(initial_report.per_beam_dl_sat[b] if beam.demand_dl_kbits else 100,
                   initial_report.per_beam_ul_sat[b] if beam.demand_ul_kbits else 100)

    pivot = min(range(sc.num_beams), key=satisfaction)
    direct = {j if i == pivot else i for i, j in sc.interference_edges if pivot in (i, j)}
    coupling = np.zeros(sc.num_beams)
    for weights in (sc.interference_dl, sc.interference_ul):
        if weights is not None:
            coupling += weights[pivot] + weights[:, pivot]
    active = ((initial.x_dl[pivot] == 1) | (initial.x_ul[pivot] == 1)).astype(int)
    overlap = (initial.x_dl + initial.x_ul) @ active
    others = [b for b in range(sc.num_beams) if b != pivot]
    others.sort(key=lambda b: (b in direct, coupling[b], overlap[b]), reverse=True)
    free = {pivot, *others[:2]}
    fixed = tuple(b for b in range(sc.num_beams) if b not in free)
    name = "Fixed common slots + restricted MILP" if freeze_common_slots else "Greedy/CBH portfolio + restricted MILP"
    candidate = solve_milp(sc, time_limit_s=time_limit_s, mip_rel_gap=mip_rel_gap, fixed_pattern=(initial, fixed),
                           freeze_common_slots=freeze_common_slots)
    if not candidate.status.startswith("FAILED"):
        report = verify_schedule(sc, candidate)
        if report.feasible and report.objective > initial_report.objective + 1e-6:
            return replace(candidate, name=name, solve_time_s=time.perf_counter() - t0)
    return replace(initial, name=name, solve_time_s=time.perf_counter() - t0,
                   status=f"Kept verified initial solution. {candidate.status}",
                   neighborhood_upper_bound=candidate.neighborhood_upper_bound)


def solve_fairness_candidate(
    sc: NTNScenario, initial: ScheduleSolution, report: VerificationReport,
    *, time_limit_s: float, throughput_retention: float,
) -> ScheduleSolution:
    """Reallocate the worst stream and the beams occupying its direction's saturated slots."""
    streams = [(value, b, dl) for b, beam in enumerate(sc.beams) for value, dl, demand in (
        (report.per_beam_dl_sat[b], True, beam.demand_dl_kbits),
        (report.per_beam_ul_sat[b], False, beam.demand_ul_kbits),
    ) if demand > 0]
    _, pivot, dl = min(streams)
    x = initial.x_dl if dl else initial.x_ul
    capacity = sc.config.m_dl if dl else sc.config.m_ul
    blocked = (x.sum(axis=0) >= capacity) & (x[pivot] == 0)
    usage = x[:, blocked].sum(axis=1)
    satisfaction = report.per_beam_dl_sat if dl else report.per_beam_ul_sat
    other = sorted((b for b in range(sc.num_beams) if b != pivot),
                   key=lambda b: (usage[b], satisfaction[b]), reverse=True)
    reopened = {pivot, *other[:2]}
    fixed = tuple(b for b in range(sc.num_beams) if b not in reopened)
    steady_kbits = report.served_dl_kbits + report.served_ul_kbits
    return solve_milp(sc, time_limit_s=time_limit_s, fixed_pattern=(initial, fixed), freeze_common_slots=True,
                      fairness_throughput_floor_kbits=throughput_retention * steady_kbits)


def warm_start_repair(
    sc_new: NTNScenario,
    prev_sol: ScheduleSolution,
    alns_budget_ms: float = 25.0,
    seed: int = 42,
    *,
    previous_scenario: NTNScenario | None = None,
) -> ScheduleSolution:
    """
    Stage 4: Multi-Epoch Warm-Start Repair.
    Inherits the previous epoch's schedule, strips only newly conflicting slots
    caused by guard-band / interference drift, restores any broken common/DCI/ACK
    links, and runs fast local re-packing. Use plan_pattern_transition to switch
    from the previous steady pattern to the returned steady pattern.
    Provide previous_scenario when the visible subset of the ground grid changes.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    B, T = sc_new.num_beams, sc_new.num_slots
    st = _ScheduleState(sc_new)
    fields = ("x_dl", "x_ul", "d_pdsch", "u_pusch", "c_dl", "c_ul")
    old_b = previous_scenario.num_beams if previous_scenario is not None else B
    if any(getattr(prev_sol, name).shape != (old_b, T) for name in fields):
        raise ValueError("Warm start requires a previous schedule on the same beam-slot grid.")
    if previous_scenario is not None:
        if previous_scenario.config.t_slot_ms != sc_new.config.t_slot_ms:
            raise ValueError("Warm start requires an unchanged slot duration.")
        old_indices = {beam.beam_id: i for i, beam in enumerate(previous_scenario.beams)}
        common = [(j, old_indices[beam.beam_id]) for j, beam in enumerate(sc_new.beams) if beam.beam_id in old_indices]
        if any(not np.array_equal(sc_new.beams[j].ecef_km, previous_scenario.beams[i].ecef_km) for j, i in common):
            raise ValueError("Matching beam IDs must refer to the same ground position.")
        projected = {name: np.zeros((B, T), dtype=np.int8) for name in fields}
        for name, values in projected.items():
            old_values = getattr(prev_sol, name)
            for j, i in common:
                values[j] = old_values[i]
        prev_sol = replace(prev_sol, **projected)

    # Step 1: Copy common channels that remain conflict-free, then fill any missing ones
    for b in range(B):
        if st.cfg.paired_common_channels:
            ssb = np.flatnonzero(prev_sol.c_dl[b])
            prach = np.flatnonzero(prev_sol.c_ul[b])
            if st.cfg.n_dl_com and len(ssb) == len(prach) == 1:
                t, s = int(ssb[0]), int(prach[0])
                if (t in sc_new.prach_ssb_candidates(b, s) and st.can_illum_dl(b, t)
                        and st.can_illum_ul(b, s) and not st.guard_conflict(b, t, s)):
                    st.add_illum_dl(b, t)
                    st.add_illum_ul(b, s)
                    st.c_dl[b, t] = st.c_ul[b, s] = 1
            continue
        for t in np.flatnonzero(prev_sol.c_dl[b]):
            if st.c_dl[b].sum() == st.cfg.n_dl_com:
                break
            if st.can_illum_dl(b, int(t)):
                st.add_illum_dl(b, int(t))
                st.c_dl[b, int(t)] = 1
        for s in np.flatnonzero(prev_sol.c_ul[b]):
            if st.c_ul[b].sum() == st.cfg.n_ul_com:
                break
            if st.can_illum_ul(b, int(s)):
                st.add_illum_ul(b, int(s))
                st.c_ul[b, int(s)] = 1
    if not _place_common_channels(st, rng):
        st = _common_channel_state(sc_new, rng)

    # Step 2: Copy non-conflicting illuminated unicast DL and UL slots
    # Prioritize higher-weight beams if new interference edges appeared
    beam_order = sorted(
        range(B),
        key=lambda b: sc_new.beams[b].weight_dl * sc_new.beams[b].rate_dl_mbps_slot,
        reverse=True,
    )
    # First copy conflict-free UL illuminations (to serve as ACK anchors)
    for b in beam_order:
        for s in np.flatnonzero(prev_sol.x_ul[b]):
            s = int(s)
            if st.can_illum_ul(b, s):
                st.add_illum_ul(b, s)

    # Copy conflict-free DL illuminations & PDSCH if ACK slot is available
    for b in beam_order:
        for t in np.flatnonzero(prev_sol.d_pdsch[b]):
            t = int(t)
            if st.remaining_dl_slots(b) <= 0:
                break
            if st.c_dl[b, t] == 0 and st.can_illum_dl(b, t):
                ack_s = _find_best_ack_slot(st, b, t, allow_new=False)
                if ack_s >= 0:
                    st.set_pdsch(b, t, ack_s)
        # Also copy pure DCI DL slots if conflict-free
        for t in np.flatnonzero((prev_sol.x_dl[b] == 1) & (prev_sol.d_pdsch[b] == 0) & (prev_sol.c_dl[b] == 0)):
            t = int(t)
            if st.can_illum_dl(b, t):
                st.add_illum_dl(b, t)

    # Copy conflict-free PUSCH if DCI slot is available
    for b in beam_order:
        for s in np.flatnonzero(prev_sol.u_pusch[b]):
            s = int(s)
            if st.remaining_ul_slots(b) <= 0:
                break
            if st.c_ul[b, s] == 0 and st.x_ul[b, s] == 1:
                dci_t = _find_best_dci_slot(st, b, s, allow_new=False)
                if dci_t >= 0:
                    st.set_pusch(b, s, dci_t)

    # Prune any orphaned pure-control slots
    for b in range(B):
        st.prune_unused_control(b)

    # Step 3: Repair any beams with remaining unmet demand
    unmet_beams = [b for b in beam_order if st.remaining_dl_slots(b) > 0 or st.remaining_ul_slots(b) > 0]
    for b in unmet_beams:
        _pack_coupled_bursts_for_beam(st, b, max_burst_len=12, rng=None)

    # Step 4: Brief ALNS polish within remaining budget
    best_st = st.clone()
    best_obj = best_st.objective()
    cur_st = best_st.clone()
    iterations = 0
    deadline = time.perf_counter() + alns_budget_ms / 1000.0
    while time.perf_counter() < deadline:
        unmet = [b for b in range(B) if cur_st.remaining_dl_slots(b) > 0 or cur_st.remaining_ul_slots(b) > 0]
        if not unmet:
            break
        cand_st = cur_st.clone()
        pivot = int(rng.choice(unmet))
        destroy_set = [pivot]
        if cand_st.adj[pivot]:
            destroy_set.append(int(rng.choice(cand_st.adj[pivot])))
        for b in destroy_set:
            cand_st.clear_beam_unicast(b)
        if not all(_pack_coupled_bursts_for_beam(cand_st, b, max_burst_len=10, rng=rng, deadline=deadline)
                   for b in destroy_set):
            break
        iterations += 1
        if cand_st.objective() > best_obj + 1e-6:
            best_obj = cand_st.objective()
            best_st = cand_st.clone()
            cur_st = cand_st

    return best_st.to_solution("CBH-WarmStart", time.perf_counter() - t0, iterations)
