"""
Strict independent verifier for LEO Regenerative NTN HD-FDD beam-slot schedules.

Checks all constraints (C1)-(C9) defined in the technical report.
and computes throughput, fairness, energy penalty, and objective.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import networkx as nx
import numpy as np

from ntn_geometry import FAIRNESS_TIERS, INTERFERENCE_TOL, NTNScenario, fairness_credit


@dataclass
class ScheduleSolution:
    """Container for a complete beam-slot allocation solution."""
    name: str
    x_dl: np.ndarray        # shape (B, T), int8 in {0, 1}
    x_ul: np.ndarray        # shape (B, T), int8 in {0, 1}
    d_pdsch: np.ndarray     # shape (B, T), int8 in {0, 1}
    u_pusch: np.ndarray     # shape (B, T), int8 in {0, 1}
    c_dl: np.ndarray        # shape (B, T), int8 in {0, 1}
    c_ul: np.ndarray        # shape (B, T), int8 in {0, 1}
    solve_time_s: float = 0.0
    upper_bound: Optional[float] = None
    status: str = "OK"
    alns_iterations: int = 0
    neighborhood_upper_bound: Optional[float] = None
    ack_slots: Optional[np.ndarray] = None  # UL slot for each active PDSCH; -1 for unused entries


@dataclass
class VerificationReport:
    feasible: bool
    violations: List[str] = field(default_factory=list)
    objective: float = 0.0
    served_dl_kbits: float = 0.0
    served_ul_kbits: float = 0.0
    total_demand_dl_kbits: float = 0.0
    total_demand_ul_kbits: float = 0.0
    dl_satisfaction_pct: float = 0.0
    ul_satisfaction_pct: float = 0.0
    total_satisfaction_pct: float = 0.0
    total_illuminated_dl_slots: int = 0
    total_illuminated_ul_slots: int = 0
    pure_ctrl_dl_slots: int = 0
    pure_ctrl_ul_slots: int = 0
    per_beam_dl_sat: List[float] = field(default_factory=list)
    per_beam_ul_sat: List[float] = field(default_factory=list)
    ack_matches: List[Dict[int, int]] = field(default_factory=list)
    fairness_index: float = 0.0
    min_satisfaction_pct: float = 0.0
    peak_interference_dl: float = 0.0
    peak_interference_ul: float = 0.0

    def summary(self, name: str, solve_time_s: float) -> str:
        status = "FEASIBLE" if self.feasible else f"INFEASIBLE ({len(self.violations)} violations)"
        return (
            f"[{name}] {status} | Obj={self.objective:,.2f} | "
            f"Sat: Total={self.total_satisfaction_pct:.2f}% "
            f"(DL={self.dl_satisfaction_pct:.2f}%, UL={self.ul_satisfaction_pct:.2f}%) | "
            f"Min={self.min_satisfaction_pct:.2f}% Fairness={self.fairness_index:.4f} | "
            f"Slots(DL/UL)={self.total_illuminated_dl_slots}/{self.total_illuminated_ul_slots} "
            f"(PureCtrl={self.pure_ctrl_dl_slots}/{self.pure_ctrl_ul_slots}) | "
            f"Time={solve_time_s*1000:.1f} ms"
        )


def match_ack_slots(
    d_row: np.ndarray,
    x_ul_row: np.ndarray,
    w_ack: List[List[int]],
    c_ack: Optional[int],
) -> Dict[int, int]:
    """
    Return a maximum matching of active PDSCH slots to active UL slots.
    """
    active_d = [int(t) for t in np.flatnonzero(d_row)]
    if not active_d:
        return {}
    if c_ack is None:
        matches = {}
        for t in active_d:
            s = next((slot for slot in w_ack[t] if x_ul_row[slot]), None)
            if s is not None:
                matches[t] = s
        return matches

    # Exact max-flow check on bipartite graph (PDSCH slots -> active UL slots)
    G = nx.DiGraph()
    src, snk = "SRC", "SNK"
    active_ul = set(int(s) for s in np.flatnonzero(x_ul_row))
    for t in active_d:
        d_node = ("D", t)
        G.add_edge(src, d_node, capacity=1)
        for s in w_ack[t]:
            if s in active_ul:
                u_node = ("U", s)
                G.add_edge(d_node, u_node, capacity=1)
    for s in active_ul:
        G.add_edge(("U", s), snk, capacity=int(c_ack))

    if src not in G or snk not in G:
        return {}
    _, flow = nx.maximum_flow(G, src, snk)
    return {t: s for t in active_d for (_, s), amount in flow[("D", t)].items() if amount}


def check_ack_slots(sc: NTNScenario, data: np.ndarray, illumination: np.ndarray,
                    slots: np.ndarray) -> list[dict[int, int]] | None:
    """Return a supplied matching only if every scheduled feedback and receive load is valid."""
    if not isinstance(slots, np.ndarray) or slots.shape != data.shape or slots.dtype.kind not in "iu":
        return None
    beams, times = np.nonzero(data)
    feedback = slots[beams, times]
    if np.any(feedback < 0) or np.any(feedback >= sc.num_slots):
        return None
    allowed = np.zeros((sc.num_slots, sc.num_slots), dtype=bool)
    for t, window in enumerate(sc.w_ack):
        allowed[t, window] = True
    if not np.all(allowed[times, feedback] & (illumination[beams, feedback] == 1)):
        return None
    capacity = sc.config.c_ack
    if capacity is not None:
        load = np.bincount(beams * sc.num_slots + feedback.astype(np.intp), minlength=data.size)
        if np.any(load > capacity):
            return None
    matched: list[dict[int, int]] = [{} for _ in sc.beams]
    for b, t, s in zip(beams.tolist(), times.tolist(), feedback.tolist()):
        matched[b][t] = s
    return matched


def verify_schedule(sc: NTNScenario, sol: ScheduleSolution, *, min_beam_service_ratio: float | None = None) -> VerificationReport:
    """Verify (C1)-(C9) and the optional steady per-beam service floor (C10)."""
    if min_beam_service_ratio is not None and not 0 <= min_beam_service_ratio <= 1:
        raise ValueError("The minimum beam service ratio must be in [0, 1].")
    B, T = sc.num_beams, sc.num_slots
    cfg = sc.config
    violations: List[str] = []

    arrays = []
    for arr_name in ("x_dl", "x_ul", "d_pdsch", "u_pusch", "c_dl", "c_ul"):
        try:
            arr = np.asarray(getattr(sol, arr_name))
        except (TypeError, ValueError):
            violations.append(f"Invalid matrix for {arr_name}")
            continue
        if arr.shape != (B, T):
            violations.append(f"Shape mismatch for {arr_name}: {arr.shape} != {(B, T)}")
        elif arr.dtype.kind not in "biuf" or not np.all((arr == 0) | (arr == 1)):
            violations.append(f"Non-binary values detected in {arr_name}")
        else:
            arrays.append(arr.astype(np.int8, copy=False))
    if violations:
        return VerificationReport(feasible=False, violations=violations)
    x_dl, x_ul, d_pdsch, u_pusch, c_dl, c_ul = arrays

    # (C1) Active beam limits per slot
    dl_counts = x_dl.sum(axis=0)
    ul_counts = x_ul.sum(axis=0)
    if np.any(dl_counts > cfg.m_dl):
        bad = np.flatnonzero(dl_counts > cfg.m_dl)
        violations.append(f"(C1-DL) Exceeded M_DL={cfg.m_dl} at {len(bad)} slots (max={dl_counts.max()})")
    if np.any(ul_counts > cfg.m_ul):
        bad = np.flatnonzero(ul_counts > cfg.m_ul)
        violations.append(f"(C1-UL) Exceeded M_UL={cfg.m_ul} at {len(bad)} slots (max={ul_counts.max()})")

    # (C2) Co-channel interference pairs
    c2_dl_bad = 0
    c2_ul_bad = 0
    for i, j in sc.interference_edges:
        c2_dl_bad += int(np.sum((x_dl[i] + x_dl[j]) > 1))
        c2_ul_bad += int(np.sum((x_ul[i] + x_ul[j]) > 1))
    if c2_dl_bad > 0:
        violations.append(f"(C2-DL) Co-channel interference violations: {c2_dl_bad} pair-slots")
    if c2_ul_bad > 0:
        violations.append(f"(C2-UL) Co-channel interference violations: {c2_ul_bad} pair-slots")

    peaks = []
    for label, weights, x, limit in (
        ("DL", sc.interference_dl, x_dl, cfg.interference_limit_dl),
        ("UL", sc.interference_ul, x_ul, cfg.interference_limit_ul),
    ):
        loads = (weights @ x)[x == 1] if weights is not None else np.empty(0)
        peaks.append(float(loads.max(initial=0.0)))
        bad = np.count_nonzero(loads > limit + INTERFERENCE_TOL)
        if bad:
            violations.append(f"(C9-{label}) Aggregate interference exceeds {limit:g} at {bad} active beam-slots")

    # (C3) Common + unicast <= illuminated
    if np.any((c_dl + d_pdsch) > x_dl):
        cnt = int(np.sum((c_dl + d_pdsch) > x_dl))
        violations.append(f"(C3-DL) c_dl + d_pdsch > x_dl at {cnt} beam-slots")
    if np.any((c_ul + u_pusch) > x_ul):
        cnt = int(np.sum((c_ul + u_pusch) > x_ul))
        violations.append(f"(C3-UL) c_ul + u_pusch > x_ul at {cnt} beam-slots")

    # (C4) HD-FDD guard band
    c4_bad = 0
    for b in range(B):
        gb = sc.beams[b].guard_band
        active_dl = np.flatnonzero(x_dl[b])
        for t in active_dl:
            for delta in gb:
                s = (int(t) + delta) % T if cfg.cyclic else int(t) + delta
                if 0 <= s < T and x_ul[b, s] == 1:
                    c4_bad += 1
    if c4_bad > 0:
        violations.append(f"(C4) HD-FDD guard-band collisions: {c4_bad}")

    # (C5) DCI -> PUSCH (PDCCH CCE sufficient)
    c5_bad = 0
    for b in range(B):
        for s in np.flatnonzero(u_pusch[b]):
            if not any(x_dl[b, t] == 1 for t in sc.w_dci[int(s)]):
                c5_bad += 1
    if c5_bad > 0:
        violations.append(f"(C5) Unscheduled PUSCH slots (no DCI in window): {c5_bad}")

    # (C6) A checked constructive assignment is a certificate; otherwise find a matching.
    ack_matches = check_ack_slots(sc, d_pdsch, x_ul, sol.ack_slots) if sol.ack_slots is not None else None
    if ack_matches is None:
        ack_matches = [match_ack_slots(d_pdsch[b], x_ul[b], sc.w_ack, cfg.c_ack) for b in range(B)]
        c6_bad = int(d_pdsch.sum()) - sum(map(len, ack_matches))
        if c6_bad:
            violations.append(f"(C6) Unmatched PDSCH HARQ-ACK slots (C_ACK={cfg.c_ack}): {c6_bad}")

    # (C8) Common channel counts
    for b in range(B):
        if int(c_dl[b].sum()) != cfg.n_dl_com:
            violations.append(f"(C8-DL) Beam {b}: c_dl sum={int(c_dl[b].sum())} != {cfg.n_dl_com}")
        if int(c_ul[b].sum()) != cfg.n_ul_com:
            violations.append(f"(C8-UL) Beam {b}: c_ul sum={int(c_ul[b].sum())} != {cfg.n_ul_com}")
        if cfg.paired_common_channels and cfg.n_dl_com:
            if c_dl[b, sc.ssb_window_slots:].any():
                violations.append(f"(C8-SSB) Beam {b}: SSB outside the shared window")
            if any(not c_dl[b, :len(sc.prach_ssb_candidates(b, int(s)))].any() for s in np.flatnonzero(c_ul[b])):
                violations.append(f"(C8-PRACH) Beam {b}: no valid paired SSB earlier in this cycle")

    # (C7) Compute served traffic and objective
    served_dl = 0.0
    served_ul = 0.0
    tot_dem_dl = 0.0
    tot_dem_ul = 0.0
    weighted_sum = 0.0
    per_beam_dl_sat = []
    per_beam_ul_sat = []
    fractions = []
    credit = 0.0

    for b in range(B):
        bm = sc.beams[b]
        q_dl = min(bm.demand_dl_kbits, bm.rate_dl_mbps_slot * float(d_pdsch[b].sum()))
        q_ul = min(bm.demand_ul_kbits, bm.rate_ul_mbps_slot * float(u_pusch[b].sum()))
        if min_beam_service_ratio is not None:
            floor = min_beam_service_ratio * (bm.demand_dl_kbits + bm.demand_ul_kbits)
            if q_dl + q_ul < floor - 1e-7:
                violations.append(f"(C10) Beam {bm.beam_id}: {q_dl + q_ul:.6g} < {floor:.6g} kbit")
        served_dl += q_dl
        served_ul += q_ul
        tot_dem_dl += bm.demand_dl_kbits
        tot_dem_ul += bm.demand_ul_kbits
        weighted_sum += bm.weight_dl * q_dl + bm.weight_ul * q_ul
        for q, demand in ((q_dl, bm.demand_dl_kbits), (q_ul, bm.demand_ul_kbits)):
            if demand > 0:
                fractions.append(q / demand)
                credit += fairness_credit(q, demand)
        per_beam_dl_sat.append(100.0 * q_dl / max(1e-9, bm.demand_dl_kbits))
        per_beam_ul_sat.append(100.0 * q_ul / max(1e-9, bm.demand_ul_kbits))

    illum_dl = int(x_dl.sum())
    illum_ul = int(x_ul.sum())
    pure_dl = int(np.sum((x_dl == 1) & (d_pdsch == 0) & (c_dl == 0)))
    pure_ul = int(np.sum((x_ul == 1) & (u_pusch == 0) & (c_ul == 0)))
    fair_bonus = sc.fairness_bonus if min_beam_service_ratio is None else 0.0
    obj = weighted_sum + fair_bonus * credit - cfg.lambda_energy * (illum_dl + illum_ul)

    return VerificationReport(
        feasible=(len(violations) == 0),
        violations=violations,
        objective=obj,
        served_dl_kbits=served_dl,
        served_ul_kbits=served_ul,
        total_demand_dl_kbits=tot_dem_dl,
        total_demand_ul_kbits=tot_dem_ul,
        dl_satisfaction_pct=100.0 * served_dl / max(1e-9, tot_dem_dl),
        ul_satisfaction_pct=100.0 * served_ul / max(1e-9, tot_dem_ul),
        total_satisfaction_pct=100.0 * (served_dl + served_ul) / max(1e-9, tot_dem_dl + tot_dem_ul),
        total_illuminated_dl_slots=illum_dl,
        total_illuminated_ul_slots=illum_ul,
        pure_ctrl_dl_slots=pure_dl,
        pure_ctrl_ul_slots=pure_ul,
        per_beam_dl_sat=per_beam_dl_sat,
        per_beam_ul_sat=per_beam_ul_sat,
        ack_matches=ack_matches,
        fairness_index=credit / (len(fractions) * sum(FAIRNESS_TIERS)) if fractions else 0.0,
        min_satisfaction_pct=100 * min(fractions, default=0.0),
        peak_interference_dl=peaks[0],
        peak_interference_ul=peaks[1],
    )
