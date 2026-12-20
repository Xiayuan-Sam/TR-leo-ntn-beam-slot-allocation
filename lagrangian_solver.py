"""
Lagrangian Dual Decomposition Solver (Section 9.3, Scheme A) for Large-Scale
LEO Regenerative NTN HD-FDD Beam-Slot Joint Allocation.

Dualizes the cross-beam coupling constraints:
  - (C1) Active beam limits per slot:  sum_b x_dl[b,t] <= M_DL, sum_b x_ul[b,t] <= M_UL
  - (C2) Clique interference limits:   sum_{b in C} x_dl[b,t] <= 1, sum_{b in C} x_ul[b,t] <= 1

Decomposes into B completely independent single-beam subproblems Phi_b(alpha, beta),
solved in parallel with exact (C3)-(C8) constraints (including exact C_ACK flow).
Updates dual multipliers via Polyak subgradient descent to produce:
  1. A global upper bound via relaxation of cumulative interference (C9);
  2. Dual-price-guided Primal Recovery feasible schedules verified against (C1)-(C9).
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from heuristic_solver import (
    _ScheduleState,
    _common_channel_state,
    _fill_remaining_single_side,
    _find_best_coupled_burst_move,
)
from ntn_geometry import FAIRNESS_LINES, FAIRNESS_TIERS, NTNScenario
from verifier import ScheduleSolution, verify_schedule


@dataclass
class LagrangianResult:
    best_solution: ScheduleSolution
    best_dual_ub: float
    dual_history: List[float] = field(default_factory=list)
    primal_history: List[float] = field(default_factory=list)
    solve_time_s: float = 0.0
    iterations: int = 0


class _SingleBeamLP:
    """Reusable LP matrix structure for single-beam Lagrangian subproblem Phi_b."""

    def __init__(self, sc: NTNScenario, beam_id: int):
        self.sc = sc
        self.b = beam_id
        self.T = sc.num_slots
        self.cfg = sc.config
        T = self.T
        bm = sc.beams[beam_id]

        # Variables: x_dl[T], x_ul[T], d[T], u[T], c_dl[T], c_ul[T], q_dl, q_ul, [z_ack]
        self.off_xdl = 0
        self.off_xul = T
        self.off_d = 2 * T
        self.off_u = 3 * T
        self.off_cdl = 4 * T
        self.off_cul = 5 * T
        self.off_qdl = 6 * T
        self.off_qul = 6 * T + 1
        self.off_fdl = 6 * T + 2
        self.off_ful = 6 * T + 3
        self.off_zack = 6 * T + 4

        use_zack = self.cfg.c_ack is not None
        t_start = np.zeros(T, dtype=np.int64)
        ack_pairs = 0
        if use_zack:
            for t in range(T):
                t_start[t] = ack_pairs
                ack_pairs += len(sc.w_ack[t])

        self.num_vars = self.off_zack + (ack_pairs if use_zack else 0)

        rows_ub, cols_ub, vals_ub, rhs_ub = [], [], [], []
        rid_ub = 0

        def add_ub(vi, vc, rhs):
            nonlocal rid_ub
            rows_ub.extend([rid_ub] * len(vi))
            cols_ub.extend(vi)
            vals_ub.extend(vc)
            rhs_ub.append(rhs)
            rid_ub += 1

        rows_eq, cols_eq, vals_eq, rhs_eq = [], [], [], []
        rid_eq = 0

        def add_eq(vi, vc, rhs):
            nonlocal rid_eq
            rows_eq.extend([rid_eq] * len(vi))
            cols_eq.extend(vi)
            vals_eq.extend(vc)
            rhs_eq.append(rhs)
            rid_eq += 1

        # (C3) c + d/u - x <= 0
        for t in range(T):
            add_ub([self.off_cdl + t, self.off_d + t, self.off_xdl + t], [1.0, 1.0, -1.0], 0.0)
            add_ub([self.off_cul + t, self.off_u + t, self.off_xul + t], [1.0, 1.0, -1.0], 0.0)

        # (C4) HD-FDD guard band
        for t in range(T):
            for delta in bm.guard_band:
                s = (t + delta) % T if self.cfg.cyclic else t + delta
                if 0 <= s < T:
                    add_ub([self.off_xdl + t, self.off_xul + s], [1.0, 1.0], 1.0)

        # (C5) DCI -> PUSCH
        ub_vars = np.ones(self.num_vars, dtype=np.float64)
        ub_vars[self.off_qdl] = bm.demand_dl_kbits
        ub_vars[self.off_qul] = bm.demand_ul_kbits

        for s in range(T):
            wts = sc.w_dci[s]
            if not wts:
                ub_vars[self.off_u + s] = 0.0
            else:
                add_ub([self.off_u + s] + [self.off_xdl + t for t in wts], [1.0] + [-1.0] * len(wts), 0.0)

        # (C6) PDSCH -> PUCCH
        if use_zack:
            rev_ack = [[] for _ in range(T)]
            for t in range(T):
                for lk, s in enumerate(sc.w_ack[t]):
                    rev_ack[s].append((t, lk))
            c_ack_f = float(self.cfg.c_ack)
            for t in range(T):
                nk = len(sc.w_ack[t])
                if nk == 0:
                    ub_vars[self.off_d + t] = 0.0
                else:
                    zt0 = self.off_zack + int(t_start[t])
                    add_eq([zt0 + lk for lk in range(nk)] + [self.off_d + t], [1.0] * nk + [-1.0], 0.0)
            for s in range(T):
                if rev_ack[s]:
                    add_ub(
                        [self.off_zack + int(t_start[t]) + lk for (t, lk) in rev_ack[s]] + [self.off_xul + s],
                        [1.0] * len(rev_ack[s]) + [-c_ack_f],
                        0.0,
                    )
        else:
            for t in range(T):
                wss = sc.w_ack[t]
                if not wss:
                    ub_vars[self.off_d + t] = 0.0
                else:
                    add_ub([self.off_d + t] + [self.off_xul + s for s in wss], [1.0] + [-1.0] * len(wss), 0.0)

        # (C7) q <= R * sum(d/u)
        add_ub([self.off_qdl] + [self.off_d + t for t in range(T)], [1.0] + [-bm.rate_dl_mbps_slot] * T, 0.0)
        add_ub([self.off_qul] + [self.off_u + s for s in range(T)], [1.0] + [-bm.rate_ul_mbps_slot] * T, 0.0)

        # (C8) Common channels
        add_eq([self.off_cdl + t for t in range(T)], [1.0] * T, float(self.cfg.n_dl_com))
        add_eq([self.off_cul + s for s in range(T)], [1.0] * T, float(self.cfg.n_ul_com))
        if self.cfg.paired_common_channels and self.cfg.n_dl_com:
            ub_vars[self.off_cdl + sc.ssb_window_slots:self.off_cul] = 0.0
            for s in range(T):
                candidates = sc.prach_ssb_candidates(beam_id, s)
                add_ub([self.off_cul + s] + [self.off_cdl + t for t in candidates],
                       [1.0] + [-1.0] * len(candidates), 0.0)

        bonus = sc.fairness_bonus
        for q, f in ((self.off_qdl, self.off_fdl), (self.off_qul, self.off_ful)):
            ub_vars[f] = sum(FAIRNESS_TIERS) if ub_vars[q] > 0 and bonus else 0.0
            if ub_vars[f] > 0:
                for slope, intercept in FAIRNESS_LINES:
                    add_ub([f, q], [1.0, -slope / ub_vars[q]], intercept)

        self.A_ub = csc_matrix((vals_ub, (rows_ub, cols_ub)), shape=(rid_ub, self.num_vars))
        self.b_ub = np.array(rhs_ub, dtype=np.float64)
        self.A_eq = csc_matrix((vals_eq, (rows_eq, cols_eq)), shape=(rid_eq, self.num_vars))
        self.b_eq = np.array(rhs_eq, dtype=np.float64)
        self.bounds = [(0.0, float(ub_vars[i])) for i in range(self.num_vars)]

        self.base_c = np.zeros(self.num_vars, dtype=np.float64)
        self.base_c[self.off_qdl] = -bm.weight_dl
        self.base_c[self.off_qul] = -bm.weight_ul
        self.base_c[self.off_fdl:self.off_ful + 1] = -bonus

    def solve(self, price_dl: np.ndarray, price_ul: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        """Solve single-beam LP subproblem for given effective slot prices."""
        c = self.base_c.copy()
        c[self.off_xdl:self.off_xdl + self.T] = price_dl
        c[self.off_xul:self.off_xul + self.T] = price_ul
        res = linprog(
            c, A_ub=self.A_ub, b_ub=self.b_ub,
            A_eq=self.A_eq, b_eq=self.b_eq,
            bounds=self.bounds, method="highs",
        )
        if not res.success or res.x is None:
            raise RuntimeError(f"Single-beam LP failed for beam {self.b}: {res.message}")
        obj_val = float(-res.fun)
        x_dl = res.x[self.off_xdl:self.off_xdl + self.T]
        x_ul = res.x[self.off_xul:self.off_xul + self.T]
        return obj_val, x_dl, x_ul


def _dual_guided_primal_recovery(
    sc: NTNScenario,
    x_dl_frac: np.ndarray,
    x_ul_frac: np.ndarray,
    price_dl: np.ndarray,
    price_ul: np.ndarray,
    rng: np.random.Generator,
) -> _ScheduleState:
    """
    Primal Recovery guided by Lagrangian dual prices and fractional LP solutions.
    Constructs a 100%-feasible schedule prioritizing slots where fractional LP
    activity is high and dual congestion price is low.
    """
    st = _common_channel_state(sc, rng)
    B, T = sc.num_beams, sc.num_slots

    # Stage 2: Order beams by dual-adjusted marginal value (highest rate/price ratio first)
    beam_order = sorted(
        range(B),
        key=lambda b: (
            sc.beams[b].weight_dl * sc.beams[b].rate_dl_mbps_slot
            + sc.beams[b].weight_ul * sc.beams[b].rate_ul_mbps_slot,
            float(x_dl_frac[b].sum() + x_ul_frac[b].sum()),
        ),
        reverse=True,
    )
    if st.fair_bonus:
        for demand_fraction in (0.25, 0.50):
            for b in beam_order:
                _fill_remaining_single_side(st, b, demand_fraction)

    for b in beam_order:
        while st.remaining_dl_slots(b) > 0 or st.remaining_ul_slots(b) > 0:
            def score_move(usable_dl, usable_ul, _b=b):
                gain = st.traffic_gain(_b, len(usable_dl), len(usable_ul))
                used_ul_set = {s for _, s in usable_dl} | {s for s, _ in usable_ul}
                dual_cost = (
                    sum(float(price_dl[_b, t]) for t, _ in usable_dl if st.x_dl[_b, t] == 0)
                    + sum(float(price_ul[_b, s]) for s in used_ul_set if st.x_ul[_b, s] == 0)
                )
                lp_bonus = (
                    sum(float(x_dl_frac[_b, t]) for t, _ in usable_dl)
                    + sum(float(x_ul_frac[_b, s]) for s in used_ul_set)
                )
                n_new = (
                    sum(1 for t, _ in usable_dl if st.x_dl[_b, t] == 0)
                    + sum(1 for s in used_ul_set if st.x_ul[_b, s] == 0)
                )
                return (gain - 0.6 * dual_cost + 5.0 * lp_bonus) / (1.0 + n_new)

            best_move, _ = _find_best_coupled_burst_move(
                st, b, max_burst_len=12, score_fn=score_move)
            if best_move is None:
                break
            for t, s in best_move[0]:
                st.set_pdsch(b, t, s)
            for s, t in best_move[1]:
                st.set_pusch(b, s, t)

        _fill_remaining_single_side(st, b)
        st.prune_unused_control(b)

    return st


def solve_lagrangian(
    sc: NTNScenario,
    max_iters: int = 25,
    primal_every: int = 5,
    max_workers: int = 8,
    seed: int = 42,
) -> LagrangianResult:
    """
    Solve the problem via Lagrangian Dual Decomposition (Section 9.3, Scheme A).
    """
    t0 = time.perf_counter()
    if min(max_iters, primal_every, max_workers) < 1:
        raise ValueError("Iteration count, recovery interval and worker count must be positive.")
    rng = np.random.default_rng(seed)
    B, T = sc.num_beams, sc.num_slots
    cfg = sc.config

    # Build reusable single-beam LPs once
    beam_lps = [_SingleBeamLP(sc, b) for b in range(B)]

    # Clique membership mapping
    cliques = sc.cliques
    num_clq = len(cliques)
    beam_cliques: List[List[int]] = [[] for _ in range(B)]
    for cid, clq in enumerate(cliques):
        for b in clq:
            beam_cliques[b].append(cid)

    # Nonnegative dual multipliers (start at 0 so iter 1 shows uncoupled UB)
    alpha_dl = np.zeros(T, dtype=np.float64)
    alpha_ul = np.zeros(T, dtype=np.float64)
    beta_dl = np.zeros((num_clq, T), dtype=np.float64)
    beta_ul = np.zeros((num_clq, T), dtype=np.float64)

    # Estimate marginal congestion price for fast warm jump after iter 0
    dl_rates = sorted([b.weight_dl * b.rate_dl_mbps_slot for b in sc.beams])
    ul_rates = sorted([b.weight_ul * b.rate_ul_mbps_slot for b in sc.beams])
    tot_dl_slots_req = sum(int(np.ceil(b.demand_dl_kbits / max(1e-9, b.rate_dl_mbps_slot))) + cfg.n_dl_com for b in sc.beams)
    tot_ul_slots_req = sum(int(np.ceil(b.demand_ul_kbits / max(1e-9, b.rate_ul_mbps_slot))) + cfg.n_ul_com for b in sc.beams)

    best_ub = float("inf")
    best_primal_obj = -float("inf")
    best_st: Optional[_ScheduleState] = None

    dual_hist: List[float] = []
    primal_hist: List[float] = []

    step_scale = 1.8
    no_improve = 0
    mom = 0.35
    d_adl = np.zeros_like(alpha_dl)
    d_aul = np.zeros_like(alpha_ul)
    d_bdl = np.zeros_like(beta_dl)
    d_bul = np.zeros_like(beta_ul)

    with ThreadPoolExecutor(max_workers=min(max_workers, B)) as pool:
        for it in range(max_iters):
            # Compute effective slot prices for every beam
            price_dl = np.full((B, T), cfg.lambda_energy, dtype=np.float64) + alpha_dl[None, :]
            price_ul = np.full((B, T), cfg.lambda_energy, dtype=np.float64) + alpha_ul[None, :]
            if num_clq > 0:
                for b in range(B):
                    if beam_cliques[b]:
                        price_dl[b] += beta_dl[beam_cliques[b]].sum(axis=0)
                        price_ul[b] += beta_ul[beam_cliques[b]].sum(axis=0)

            # Solve all B single-beam subproblems in parallel
            futures = [pool.submit(beam_lps[b].solve, price_dl[b], price_ul[b]) for b in range(B)]
            results = [f.result() for f in futures]

            sub_sum = sum(r[0] for r in results)
            x_dl_frac = np.vstack([r[1] for r in results])
            x_ul_frac = np.vstack([r[2] for r in results])

            # Dual upper bound L(alpha, beta) (valid global UB for any alpha, beta >= 0)
            const_term = (
                cfg.m_dl * float(alpha_dl.sum())
                + cfg.m_ul * float(alpha_ul.sum())
                + float(beta_dl.sum())
                + float(beta_ul.sum())
            )
            dual_ub = const_term + sub_sum

            if dual_ub < best_ub - 1e-6:
                best_ub = dual_ub
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= 3:
                    step_scale *= 0.65
                    no_improve = 0

            # Periodic Dual-Guided Primal Recovery
            if it == 0 or (it + 1) % primal_every == 0 or it == max_iters - 1:
                st = _dual_guided_primal_recovery(sc, x_dl_frac, x_ul_frac, price_dl, price_ul, rng)
                report = verify_schedule(sc, st.to_solution("Lagrangian primal recovery", 0.0))
                if report.feasible and report.objective > best_primal_obj:
                    best_primal_obj = report.objective
                    best_st = st

            dual_hist.append(best_ub)
            primal_hist.append(best_primal_obj)

            # Warm jump after iter 0 into marginal congestion price regime
            if it == 0:
                if tot_dl_slots_req > cfg.m_dl * T:
                    alpha_dl[:] = dl_rates[max(0, len(dl_rates) // 6)]
                if tot_ul_slots_req > cfg.m_ul * T:
                    alpha_ul[:] = ul_rates[max(0, len(ul_rates) // 6)]
                continue

            # Deflected Polyak subgradient update
            viol_dl = x_dl_frac.sum(axis=0) - cfg.m_dl
            viol_ul = x_ul_frac.sum(axis=0) - cfg.m_ul
            if num_clq > 0:
                viol_cdl = np.array([x_dl_frac[clq].sum(axis=0) - 1.0 for clq in cliques])
                viol_cul = np.array([x_ul_frac[clq].sum(axis=0) - 1.0 for clq in cliques])
            else:
                viol_cdl = np.zeros((0, T))
                viol_cul = np.zeros((0, T))

            d_adl = viol_dl + mom * d_adl
            d_aul = viol_ul + mom * d_aul
            d_bdl = viol_cdl + mom * d_bdl
            d_bul = viol_cul + mom * d_bul

            norm_sq = (
                float(np.sum(d_adl ** 2))
                + float(np.sum(d_aul ** 2))
                + float(np.sum(d_bdl ** 2))
                + float(np.sum(d_bul ** 2))
            )
            if norm_sq < 1e-9:
                break

            if best_st is None:
                continue
            gap = max(1.0, dual_ub - best_primal_obj)
            step = step_scale * gap / norm_sq

            alpha_dl = np.maximum(0.0, alpha_dl + step * d_adl)
            alpha_ul = np.maximum(0.0, alpha_ul + step * d_aul)
            if num_clq > 0:
                beta_dl = np.maximum(0.0, beta_dl + step * d_bdl)
                beta_ul = np.maximum(0.0, beta_ul + step * d_bul)

    elapsed = time.perf_counter() - t0
    if best_st is None:
        raise RuntimeError("Lagrangian recovery could not find a feasible primal schedule.")
    sol = best_st.to_solution("Lagrangian Dual Decomp", elapsed)
    sol.upper_bound = best_ub

    return LagrangianResult(
        best_solution=sol,
        best_dual_ub=best_ub,
        dual_history=dual_hist,
        primal_history=primal_hist,
        solve_time_s=elapsed,
        iterations=len(dual_hist),
    )
