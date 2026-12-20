"""
Exact MILP Benchmark Solver for LEO Regenerative NTN HD-FDD Beam-Slot Allocation.

Uses SciPy's native HiGHS MILP engine (`scipy.optimize.milp`) with:
  1. Maximal clique tightening for (C2) co-channel interference;
  2. Cyclic symmetry breaking when common channels have no anchored window;
  3. Exact continuous network-flow formulation for z_ack (totally unimodular
     given integer d_pdsch and x_ul -> 100% mathematically exact, much faster!).
"""

from __future__ import annotations

import time
from typing import List

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from ntn_geometry import FAIRNESS_LINES, FAIRNESS_TIERS, INTERFERENCE_TOL, NTNScenario
from verifier import ScheduleSolution


def solve_milp(
    sc: NTNScenario,
    time_limit_s: float = 30.0,
    mip_rel_gap: float = 1e-3,
    use_cliques: bool = True,
    symmetry_break: bool = True,
    verbose: bool = False,
    *,
    fixed_pattern: tuple[ScheduleSolution, tuple[int, ...]] | None = None,
    freeze_common_slots: bool = False,
    fairness_throughput_floor_kbits: float | None = None,
    min_beam_service_ratio: float | None = None,
) -> ScheduleSolution:
    """
    Solve (C1)-(C9), with an optional hard per-beam service floor (C10).
    """
    t0 = time.perf_counter()
    B, T = sc.num_beams, sc.num_slots
    cfg = sc.config
    BT = B * T
    if freeze_common_slots and fixed_pattern is None:
        raise ValueError("Freezing common slots requires an incumbent pattern.")
    if fairness_throughput_floor_kbits is not None and (
        not np.isfinite(fairness_throughput_floor_kbits) or fairness_throughput_floor_kbits < 0
    ):
        raise ValueError("The fairness repair throughput floor must be finite and nonnegative.")
    maximize_minimum = fairness_throughput_floor_kbits is not None
    if min_beam_service_ratio is not None:
        if not 0 <= min_beam_service_ratio <= 1:
            raise ValueError("The minimum beam service ratio must be in [0, 1].")
        if maximize_minimum:
            raise ValueError("Choose either a per-beam floor or the legacy max-min objective.")

    # Variable index layout:
    #   [0, BT)       : x_dl[b, t]      (binary)
    #   [BT, 2BT)     : x_ul[b, s]      (binary)
    #   [2BT, 3BT)    : d_pdsch[b, t]   (binary)
    #   [3BT, 4BT)    : u_pusch[b, s]   (binary)
    #   [4BT, 5BT)    : c_dl[b, t]      (binary)
    #   [5BT, 6BT)    : c_ul[b, s]      (binary)
    #   [6BT, 6BT+B)  : q_dl[b]         (continuous, >= 0)
    #   [6BT+B, 6BT+2B): q_ul[b]        (continuous, >= 0)
    #   [6BT+2B, ...) : z_ack[b, t, k]  (continuous in [0, 1], exact by TU!) if c_ack is not None
    off_xdl = 0
    off_xul = BT
    off_d = 2 * BT
    off_u = 3 * BT
    off_cdl = 4 * BT
    off_cul = 5 * BT
    off_qdl = 6 * BT
    off_qul = 6 * BT + B
    off_fdl = 6 * BT + 2 * B
    off_ful = 6 * BT + 3 * B
    off_zack = 6 * BT + 4 * B

    use_zack = cfg.c_ack is not None
    # Map (t -> list of s in w_ack[t]) to compact contiguous indices per beam
    ack_pairs_per_beam = sum(len(sc.w_ack[t]) for t in range(T))
    num_zack = (B * ack_pairs_per_beam) if use_zack else 0
    off_eta = off_zack + num_zack
    num_vars = off_eta + int(maximize_minimum)

    # Precompute z_ack offset table for a single beam
    # z_idx(b, t, local_k) = off_zack + b * ack_pairs_per_beam + t_start[t] + local_k
    t_start = np.zeros(T, dtype=np.int64)
    if use_zack:
        acc = 0
        for t in range(T):
            t_start[t] = acc
            acc += len(sc.w_ack[t])

    # Objective: scipy.optimize.milp MINIMIZES c^T x -> negate our maximization objective
    c_obj = np.zeros(num_vars, dtype=np.float64)
    c_obj[off_xdl:off_xdl + BT] = cfg.lambda_energy
    c_obj[off_xul:off_xul + BT] = cfg.lambda_energy
    for b in range(B):
        c_obj[off_qdl + b] = -sc.beams[b].weight_dl
        c_obj[off_qul + b] = -sc.beams[b].weight_ul

    # Bounds and integrality
    lb = np.zeros(num_vars, dtype=np.float64)
    ub = np.ones(num_vars, dtype=np.float64)
    integrality = np.zeros(num_vars, dtype=np.int8)
    integrality[0:6 * BT] = 1  # x_dl, x_ul, d, u, c_dl, c_ul are binary

    fair_bonus = 0.0 if maximize_minimum or min_beam_service_ratio is not None else sc.fairness_bonus
    for b in range(B):
        ub[off_qdl + b] = sc.beams[b].demand_dl_kbits
        ub[off_qul + b] = sc.beams[b].demand_ul_kbits
        base = b * T
        if ub[off_qdl + b] == 0:
            ub[off_d + base:off_d + base + T] = 0
        if ub[off_qul + b] == 0:
            ub[off_u + base:off_u + base + T] = 0
        for q, f in ((off_qdl + b, off_fdl + b), (off_qul + b, off_ful + b)):
            ub[f] = sum(FAIRNESS_TIERS) if ub[q] > 0 and fair_bonus else 0.0
            c_obj[f] = -fair_bonus

    # Symmetry breaking for cyclic BHTP: fix beam 0's first DL common slot at t=0
    if symmetry_break and fixed_pattern is None and not cfg.paired_common_channels and cfg.cyclic and cfg.n_dl_com >= 1:
        lb[off_cdl + 0 * T + 0] = 1.0

    if fixed_pattern is not None:
        incumbent, fixed_beams = fixed_pattern
        for off, arr in ((off_xdl, incumbent.x_dl), (off_xul, incumbent.x_ul),
                         (off_d, incumbent.d_pdsch), (off_u, incumbent.u_pusch),
                         (off_cdl, incumbent.c_dl), (off_cul, incumbent.c_ul)):
            beams = range(B) if freeze_common_slots and off in (off_cdl, off_cul) else fixed_beams
            for b in beams:
                indices = slice(off + b * T, off + (b + 1) * T)
                lb[indices] = ub[indices] = arr[b]

    # Sparse constraint builder (COO arrays)
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    lhs: List[float] = []
    rhs: List[float] = []
    row_id = 0

    def add_row(var_indices, coeffs, lo, hi):
        nonlocal row_id
        rows.extend([row_id] * len(var_indices))
        cols.extend(var_indices)
        vals.extend(coeffs)
        lhs.append(lo)
        rhs.append(hi)
        row_id += 1

    if maximize_minimum:
        c_obj[:] = 0.0
        c_obj[off_eta] = -1.0
        demand_indices = [i for i in range(off_qdl, off_qul + B) if ub[i] > 0]
        for q in demand_indices:
            add_row([off_eta, q], [ub[q], -1.0], -np.inf, 0.0)
        add_row(demand_indices, [1.0] * len(demand_indices), fairness_throughput_floor_kbits, np.inf)

    # (C1) Active beam limits per slot
    for t in range(T):
        add_row([off_xdl + b * T + t for b in range(B)], [1.0] * B, -np.inf, float(cfg.m_dl))
        add_row([off_xul + b * T + t for b in range(B)], [1.0] * B, -np.inf, float(cfg.m_ul))

    # (C2) Co-channel interference (maximal cliques or pairwise edges)
    if use_cliques and sc.cliques:
        for clq in sc.cliques:
            k = len(clq)
            ones = [1.0] * k
            for t in range(T):
                add_row([off_xdl + b * T + t for b in clq], ones, -np.inf, 1.0)
                add_row([off_xul + b * T + t for b in clq], ones, -np.inf, 1.0)
    else:
        for i, j in sc.interference_edges:
            for t in range(T):
                add_row([off_xdl + i * T + t, off_xdl + j * T + t], [1.0, 1.0], -np.inf, 1.0)
                add_row([off_xul + i * T + t, off_xul + j * T + t], [1.0, 1.0], -np.inf, 1.0)

    # (C9) Cap total leakage into every active victim. C2 already excludes hard neighbors.
    neighbors = [set() for _ in range(B)]
    for i, j in sc.interference_edges:
        neighbors[i].add(j)
        neighbors[j].add(i)
    for weights, limit, capacity, off in (
        (sc.interference_dl, cfg.interference_limit_dl, cfg.m_dl, off_xdl),
        (sc.interference_ul, cfg.interference_limit_ul, cfg.m_ul, off_xul),
    ):
        if weights is None or capacity <= 1:
            continue
        limit += INTERFERENCE_TOL
        for b in range(B):
            interferers = [j for j in range(B) if j not in neighbors[b] and weights[b, j] > 0]
            coeffs = [float(weights[b, j]) for j in interferers]
            strongest = sorted(coeffs, reverse=True)
            if sum(strongest[:capacity - 1]) <= limit:
                continue
            slack = max(0.0, sum(strongest[:capacity]) - limit)
            for t in range(T):
                idx = [off + j * T + t for j in interferers] + [off + b * T + t]
                add_row(idx, coeffs + [slack], -np.inf, limit + slack)

    # (C3) c_dl + d_pdsch - x_dl <= 0; c_ul + u_pusch - x_ul <= 0
    for b in range(B):
        base = b * T
        for t in range(T):
            add_row([off_cdl + base + t, off_d + base + t, off_xdl + base + t], [1.0, 1.0, -1.0], -np.inf, 0.0)
            add_row([off_cul + base + t, off_u + base + t, off_xul + base + t], [1.0, 1.0, -1.0], -np.inf, 0.0)

    # (C4) HD-FDD guard band: x_dl[b, t] + x_ul[b, s] <= 1 for (s - t) in G_b
    for b in range(B):
        base = b * T
        gb = sorted(sc.beams[b].guard_band)
        for t in range(T):
            idx_dl = off_xdl + base + t
            for delta in gb:
                s = (t + delta) % T if cfg.cyclic else t + delta
                if 0 <= s < T:
                    add_row([idx_dl, off_xul + base + s], [1.0, 1.0], -np.inf, 1.0)

    # (C5) DCI -> PUSCH (PDCCH CCE sufficient): u_pusch[b, s] - sum_{t in W_dci(s)} x_dl[b, t] <= 0
    for b in range(B):
        base = b * T
        for s in range(T):
            w_ts = sc.w_dci[s]
            if not w_ts:
                ub[off_u + base + s] = 0.0
            else:
                v_idx = [off_u + base + s] + [off_xdl + base + t for t in w_ts]
                v_coef = [1.0] + [-1.0] * len(w_ts)
                add_row(v_idx, v_coef, -np.inf, 0.0)

    # (C6) PDSCH -> PUCCH (HARQ-ACK)
    if use_zack:
        # Build reverse map s -> list of (t, local_k)
        rev_ack = [[] for _ in range(T)]
        for t in range(T):
            for lk, s in enumerate(sc.w_ack[t]):
                rev_ack[s].append((t, lk))

        c_ack_f = float(cfg.c_ack)
        for b in range(B):
            base = b * T
            z_base = off_zack + b * ack_pairs_per_beam
            # (C6a) sum_{s in W_ack(t)} z_ack[b, t, s] - d_pdsch[b, t] == 0
            for t in range(T):
                n_k = len(sc.w_ack[t])
                if n_k == 0:
                    ub[off_d + base + t] = 0.0
                else:
                    zt0 = z_base + int(t_start[t])
                    v_idx = [zt0 + lk for lk in range(n_k)] + [off_d + base + t]
                    v_coef = [1.0] * n_k + [-1.0]
                    add_row(v_idx, v_coef, 0.0, 0.0)
            # (C6b) sum_{t: s in W_ack(t)} z_ack[b, t, s] - C_ACK * x_ul[b, s] <= 0
            for s in range(T):
                in_list = rev_ack[s]
                if in_list:
                    v_idx = [z_base + int(t_start[t]) + lk for (t, lk) in in_list] + [off_xul + base + s]
                    v_coef = [1.0] * len(in_list) + [-c_ack_f]
                    add_row(v_idx, v_coef, -np.inf, 0.0)
    else:
        # Compact mode (PUCCH codebook unlimited): d_pdsch[b, t] - sum_{s in W_ack(t)} x_ul[b, s] <= 0
        for b in range(B):
            base = b * T
            for t in range(T):
                w_ss = sc.w_ack[t]
                if not w_ss:
                    ub[off_d + base + t] = 0.0
                else:
                    v_idx = [off_d + base + t] + [off_xul + base + s for s in w_ss]
                    v_coef = [1.0] + [-1.0] * len(w_ss)
                    add_row(v_idx, v_coef, -np.inf, 0.0)

    # (C7) q_dl[b] - R_dl[b] * sum_t d_pdsch[b, t] <= 0 (upper bound D_b already in variable ub!)
    for b in range(B):
        base = b * T
        r_dl = sc.beams[b].rate_dl_mbps_slot
        r_ul = sc.beams[b].rate_ul_mbps_slot
        add_row([off_qdl + b] + [off_d + base + t for t in range(T)], [1.0] + [-r_dl] * T, -np.inf, 0.0)
        add_row([off_qul + b] + [off_u + base + s for s in range(T)], [1.0] + [-r_ul] * T, -np.inf, 0.0)
        if min_beam_service_ratio is not None:
            floor = min_beam_service_ratio * (ub[off_qdl + b] + ub[off_qul + b])
            add_row([off_qdl + b, off_qul + b], [1.0, 1.0], floor, np.inf)

    # (C8) Common channel counts per cycle
    for b in range(B):
        base = b * T
        add_row([off_cdl + base + t for t in range(T)], [1.0] * T, float(cfg.n_dl_com), float(cfg.n_dl_com))
        add_row([off_cul + base + s for s in range(T)], [1.0] * T, float(cfg.n_ul_com), float(cfg.n_ul_com))
        if cfg.paired_common_channels and cfg.n_dl_com:
            ub[off_cdl + base + sc.ssb_window_slots:off_cdl + base + T] = 0.0
            for s in range(T):
                candidates = sc.prach_ssb_candidates(b, s)
                add_row([off_cul + base + s] + [off_cdl + base + t for t in candidates],
                        [1.0] + [-1.0] * len(candidates), -np.inf, 0.0)
        for q, f in ((off_qdl + b, off_fdl + b), (off_qul + b, off_ful + b)):
            if ub[f] > 0:
                for slope, intercept in FAIRNESS_LINES:
                    add_row([f, q], [1.0, -slope / ub[q]], -np.inf, intercept)

    A = csc_matrix((np.array(vals, dtype=np.float64), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))),
                   shape=(row_id, num_vars))
    constraints = LinearConstraint(A, np.array(lhs, dtype=np.float64), np.array(rhs, dtype=np.float64))
    bounds = Bounds(lb, ub)

    options = {
        "time_limit": float(time_limit_s),
        "mip_rel_gap": float(mip_rel_gap),
        "disp": bool(verbose),
    }

    res = milp(c=c_obj, integrality=integrality, bounds=bounds, constraints=constraints, options=options)
    elapsed = time.perf_counter() - t0
    dual_bound = getattr(res, "mip_dual_bound", None)
    objective_bound = (float(-dual_bound) if not maximize_minimum and dual_bound is not None
                       and np.isfinite(dual_bound) else None)
    ub_val = objective_bound if fixed_pattern is None else None
    neighborhood_ub = objective_bound if fixed_pattern is not None else None

    if res.x is None:
        zeros = np.zeros((B, T), dtype=np.int8)
        return ScheduleSolution(
            name="MILP (HiGHS)",
            x_dl=zeros.copy(), x_ul=zeros.copy(),
            d_pdsch=zeros.copy(), u_pusch=zeros.copy(),
            c_dl=zeros.copy(), c_ul=zeros.copy(),
            solve_time_s=elapsed,
            upper_bound=ub_val,
            status=f"FAILED: {res.message}",
            neighborhood_upper_bound=neighborhood_ub,
        )

    x_sol = res.x
    x_dl = np.rint(x_sol[off_xdl:off_xdl + BT]).astype(np.int8).reshape((B, T))
    x_ul = np.rint(x_sol[off_xul:off_xul + BT]).astype(np.int8).reshape((B, T))
    d_pdsch = np.rint(x_sol[off_d:off_d + BT]).astype(np.int8).reshape((B, T))
    u_pusch = np.rint(x_sol[off_u:off_u + BT]).astype(np.int8).reshape((B, T))
    c_dl = np.rint(x_sol[off_cdl:off_cdl + BT]).astype(np.int8).reshape((B, T))
    c_ul = np.rint(x_sol[off_cul:off_cul + BT]).astype(np.int8).reshape((B, T))

    return ScheduleSolution(
        name="MILP (HiGHS)",
        x_dl=x_dl, x_ul=x_ul,
        d_pdsch=d_pdsch, u_pusch=u_pusch,
        c_dl=c_dl, c_ul=c_ul,
        solve_time_s=elapsed,
        upper_bound=ub_val,
        neighborhood_upper_bound=neighborhood_ub,
        status=res.message,
    )
