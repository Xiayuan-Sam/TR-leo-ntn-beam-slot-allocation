"""Stronger baselines and multi-scenario sensitivity for the 313-beam HD-FDD scheduler.

The main full-pass experiment already compares the final algorithm with a quota-greedy
baseline and a no-exchange ablation. This script adds:
  1. stronger constructive / metaheuristic baselines on representative epochs of the
     313-beam arc: interleaved quota greedy, multi-start interleaved quota greedy,
     service-preserving LNS, dynamic-barrier construction without exchanges, and the
     final budgeted exchange algorithm;
  2. parameter sensitivity for load, active-beam budget, HARQ-ACK capacity, cumulative
     interference limit, hard-isolation angle and SSB window width;
  3. exact MILP comparison on small 7-beam service-floor instances.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from budgeted_service_solver import improve_service_slots, prepare_service_quota
from heuristic_solver import (_ScheduleState, _pack_coupled_bursts_for_beam,
                              solve_min_service_greedy)
from milp_solver import solve_milp
from ntn_geometry import NTNConfig, R_EARTH_KM, build_ntn_scenario, psi_from_elevation
from run_full_pass_experiment import (MIN_BEAM_SERVICE_RATIO, center_elevation, epoch_edges,
                                      traffic_inputs)
from verifier import verify_schedule


REP_EPOCHS = ((-123.0, 100), (-75.0, 100), (-1.0, 100), (75.0, 100), (121.0, 100))
BASE_RATIO = MIN_BEAM_SERVICE_RATIO


def _beam_service_arrays(sc, dl_counts, ul_counts):
    demands = np.array([(b.demand_dl_kbits, b.demand_ul_kbits) for b in sc.beams], dtype=float).reshape(-1, 2)
    rates = np.array([(b.rate_dl_mbps_slot, b.rate_ul_mbps_slot) for b in sc.beams], dtype=float).reshape(-1, 2)
    delivered = np.minimum(demands, np.column_stack((dl_counts, ul_counts)) * rates).sum(axis=1)
    demand = demands.sum(axis=1)
    return delivered, demand


def min_beam_service_pct(sc, dl_counts, ul_counts) -> float:
    delivered, demand = _beam_service_arrays(sc, dl_counts, ul_counts)
    active = demand > 0
    return 100 * float((delivered[active] / demand[active]).min(initial=1.0))


def state_service_pct(state: _ScheduleState) -> float:
    return min_beam_service_pct(state.sc, state.d_cnt, state.u_cnt)


def evaluate_solution(sc, sol, cycles: int, method: str, dimension: str, parameter: str,
                      value, epoch_idx: int, elapsed_ms: float, extra: dict | None = None) -> dict:
    report = verify_schedule(sc, sol)
    duration_s = cycles * sc.config.t_slot_ms * sc.num_slots / 1000.0
    served = cycles * (report.served_dl_kbits + report.served_ul_kbits)
    min_pct = min_beam_service_pct(sc, sol.d_pdsch.sum(axis=1), sol.u_pusch.sum(axis=1))
    row = {
        "dimension": dimension, "parameter": parameter, "value": value,
        "epoch": epoch_idx, "start_s": sc.sat_time_s, "cycles": cycles,
        "beams": sc.num_beams, "center_elevation_deg": float(center_elevation(sc.sat_time_s + duration_s / 2, sc.config)),
        "method": method, "feasible": int(report.feasible),
        "admitted": int(report.feasible and min_pct + 1e-7 >= 100 * BASE_RATIO),
        "served_kbits": served, "net_mbps": served / duration_s / 1000.0,
        "minimum_eligible_beam_pct": min_pct,
        "solve_ms": elapsed_ms,
        "beam_service_pct": " ".join(
            f"{100 * d / q:.6f}" for d, q in zip(*_beam_service_arrays(
                sc, sol.d_pdsch.sum(axis=1), sol.u_pusch.sum(axis=1))) if q > 0),
    }
    if extra:
        row.update(extra)
    return row


def choose_best(sc, candidates: list[tuple[str, object]],
                floor: float = BASE_RATIO):
    best = None
    best_key = None
    for name, sol in candidates:
        report = verify_schedule(sc, sol)
        if not report.feasible:
            continue
        min_pct = min_beam_service_pct(sc, sol.d_pdsch.sum(axis=1), sol.u_pusch.sum(axis=1))
        served = report.served_dl_kbits + report.served_ul_kbits
        key = (min_pct + 1e-7 >= 100 * floor, served, min_pct)
        if best_key is None or key > best_key:
            best_key = key
            best = (name, sol)
    if best is None:
        raise RuntimeError("No feasible candidate among baseline candidates.")
    return best


def state_from_solution(sc, sol) -> _ScheduleState:
    report = verify_schedule(sc, sol)
    if not report.feasible:
        raise ValueError(f"Cannot convert infeasible solution: {report.violations[:3]}")
    st = _ScheduleState(sc)
    for b in range(st.B):
        for t in np.flatnonzero(sol.x_dl[b]):
            st.add_illum_dl(b, int(t))
        for s in np.flatnonzero(sol.x_ul[b]):
            st.add_illum_ul(b, int(s))
        st.c_dl[b] = sol.c_dl[b]
        st.c_ul[b] = sol.c_ul[b]
    for b in range(st.B):
        for t in np.flatnonzero(sol.d_pdsch[b]):
            st.set_pdsch(b, int(t), int(report.ack_matches[b][int(t)]))
        for s in np.flatnonzero(sol.u_pusch[b]):
            dci = next((int(t) for t in sc.w_dci[int(s)] if sol.x_dl[b, int(t)] == 1), None)
            if dci is None:
                raise ValueError("PUSCH has no DCI anchor in converted solution.")
            st.set_pusch(b, int(s), dci)
    return st


def solve_service_lns(sc, cycles: int, epoch_idx: int, start_sol, time_limit_s: float,
                       floor: float = BASE_RATIO, seed: int = 42):
    """Service-preserving LNS baseline starting from the best multi-start quota solution."""
    rng = np.random.default_rng(seed + epoch_idx)
    start = perf_counter()
    deadline = start + max(0.01, time_limit_s)
    st = state_from_solution(sc, start_sol)
    cur = st.clone()
    best = st.clone()
    best_obj = best.objective()
    cur_obj = best_obj
    iterations = 0
    while perf_counter() < deadline:
        cand = cur.clone()
        delivered, demand = _beam_service_arrays(cand.sc, cand.d_cnt, cand.u_cnt)
        ratios = np.where(demand > 0, delivered / np.maximum(demand, 1e-12), 1.0)
        pivot = int(np.argmin(ratios)) if rng.random() < 0.5 else int(rng.integers(0, cand.B))
        destroy = {pivot}
        neighbors = list(cand.adj[pivot])
        if neighbors:
            k = min(len(neighbors), int(rng.integers(1, 3)))
            destroy.update(int(x) for x in rng.choice(neighbors, size=k, replace=False))
        for b in destroy:
            cand.clear_beam_unicast(b)
        ok = True
        for b in sorted(destroy):
            if not _pack_coupled_bursts_for_beam(cand, b, max_burst_len=int(rng.choice([6, 8, 12, 16])),
                                                  rng=rng, deadline=deadline):
                ok = False
                break
        iterations += 1
        if not ok or perf_counter() >= deadline:
            continue
        if state_service_pct(cand) + 1e-7 < 100 * floor:
            continue
        obj = cand.objective()
        if obj > best_obj + 1e-6:
            best_obj = obj
            best = cand.clone()
            cur = cand
            cur_obj = obj
        elif obj >= cur_obj - 1e-3:
            cur = cand
            cur_obj = obj
    sol = best.to_solution("Service LNS", (perf_counter() - start), iterations, ack_certificate=True)
    return sol, iterations


def solve_dynamic_barrier(sc, reserve: float, epoch_idx: int, budget_ms: float, exchange: bool,
                          geometry_ms: float = 0.0):
    """Complete the same DL-first incumbent in both arms and reserve time for checking."""
    start = perf_counter()
    limit_ms = min(budget_ms, 1000 * sc.config.epoch_duration_s)
    deadline = start + (limit_ms - geometry_ms) / 1000
    quota = prepare_service_quota(sc, reserve, seed=42 + epoch_idx)
    seed = quota.seed(False, float("inf"), interference_margin=True)
    state = quota.finish(seed, False, float("inf"), interference_margin=True)
    check_start = perf_counter()
    sol = state.to_solution("dynamic", 0, ack_certificate=True)
    report = verify_schedule(sc, sol)
    if not report.feasible:
        raise RuntimeError(report.violations)
    admitted = state_service_pct(state) + 1e-7 >= 100 * BASE_RATIO
    cutoff = deadline - 1.5 * (perf_counter() - check_start) - 0.025
    swaps = 0
    if exchange and admitted and perf_counter() < cutoff:
        repaired, swaps = improve_service_slots(state, quota, cutoff)
        if swaps:
            trial = repaired.to_solution("final", 0, ack_certificate=True)
            checked = verify_schedule(sc, trial, min_beam_service_ratio=BASE_RATIO)
            if (checked.feasible and checked.served_dl_kbits + checked.served_ul_kbits >
                    report.served_dl_kbits + report.served_ul_kbits):
                sol = trial
    return sol, {"swaps": swaps, "elapsed_ms": geometry_ms + 1000 * (perf_counter() - start)}


def steady_methods(sc, cycles, epoch_idx, reserve, geometry_ms, budget_ms, lns_ms,
                   *, include_plain=True, include_control=True):
    """Time geometry through independent verification and selection, excluding CSV diagnostics."""
    limit = min(budget_ms, sc.config.epoch_duration_s * 1000)

    def result(name, sol, elapsed, **extra):
        return name, sol, elapsed, dict(geometry_ms=geometry_ms, online_limit_ms=limit,
                                        deadline_missed=int(elapsed > limit), **extra)

    if include_plain:
        start = perf_counter()
        plain = solve_min_service_greedy(sc, reserve, seed=42 + epoch_idx)
        choose_best(sc, [("plain", plain)])
        yield result("quota_greedy", plain, geometry_ms + 1000 * (perf_counter() - start))

    # The two-start solution is a measured prefix of the four-start search.
    best_sol = None
    total_ms = geometry_ms
    for retry in range(2):
        start = perf_counter()
        candidates = [] if best_sol is None else [("incumbent", best_sol)]
        for uplink_first in (False, True):
            candidate = solve_min_service_greedy(sc, reserve, seed=42 + epoch_idx + 1000 * retry,
                                                 interleave=True, uplink_first=uplink_first)
            candidates.append((str(uplink_first), candidate))
        _, best_sol = choose_best(sc, candidates)
        total_ms += 1000 * (perf_counter() - start)
        if retry or include_plain:
            yield result("multistart_quota" if retry else "interleaved_quota", best_sol, total_ms)

    if lns_ms:
        start = perf_counter()
        sol, iters = solve_service_lns(sc, cycles, epoch_idx, best_sol, lns_ms / 1000)
        choose_best(sc, [("lns", sol)])
        yield result("service_lns", sol, total_ms + 1000 * (perf_counter() - start),
                     lns_iterations=iters, lns_search_ms=1000 * sol.solve_time_s)

    for exchange in ((False, True) if include_control else (True,)):
        sol, meta = solve_dynamic_barrier(sc, reserve, epoch_idx, budget_ms, exchange, geometry_ms)
        yield result("final_budgeted" if exchange else "dynamic_barrier", sol,
                     meta["elapsed_ms"], swaps=meta["swaps"])


def build_313_base(cfg_base: NTNConfig, load_scale: float = 0.50, *, seed: int = 42):
    ref = build_ntn_scenario(replace(cfg_base, epoch_duration_s=0), sat_time_s=0, pass_offset_y_km=0,
                             allow_partial_coverage=True, whole_beam_coverage=True, seed=seed)
    ids = [b.beam_id for b in ref.beams]
    grid = np.zeros((1 + 3 * cfg_base.num_rings_hex * (cfg_base.num_rings_hex + 1), 2))
    grid[ids] = traffic_inputs(ref)[0]
    return ids, grid


def build_313_scenario(cfg: NTNConfig, ids, grid, start_s: float, cycles: int, epoch_id: int, load_scale: float):
    cycle_s = cfg.cycle_slots * cfg.t_slot_ms / 1000.0
    return build_ntn_scenario(replace(cfg, epoch_duration_s=cycles * cycle_s), sat_time_s=start_s,
                              epoch_id=epoch_id, pass_offset_y_km=0,
                              custom_demands=tuple((grid * load_scale).T),
                              allow_partial_coverage=True, beam_ids=ids,
                              whole_beam_coverage=True)


def sensitivity_variants():
    base = dict(load_scale=0.50, cfg={})
    return [
        ("base", "Base configuration", 0.50, {}),
        ("load", "Load scale", 0.35, {}),
        ("load", "Load scale", 0.65, {}),
        ("m", "Active beam limit M_DL=M_UL", 32, {"m_dl": 32, "m_ul": 32}),
        ("m", "Active beam limit M_DL=M_UL", 96, {"m_dl": 96, "m_ul": 96}),
        ("c_ack", "HARQ-ACK capacity C_ACK", 4, {"c_ack": 4}),
        ("c_ack", "HARQ-ACK capacity C_ACK", 16, {"c_ack": 16}),
        ("interference_limit", "Cumulative interference limit", 0.15, {"interference_limit_dl": 0.15, "interference_limit_ul": 0.15}),
        ("interference_limit", "Cumulative interference limit", 0.35, {"interference_limit_dl": 0.35, "interference_limit_ul": 0.35}),
        ("gamma_min", "Hard-isolation angle γ_min (deg)", 5.5, {"gamma_min_deg": 5.5}),
        ("gamma_min", "Hard-isolation angle γ_min (deg)", 7.5, {"gamma_min_deg": 7.5}),
        ("ssb_window", "SSB window (ms)", 2.5, {"ssb_window_ms": 2.5}),
    ]


def run_sensitivity(output_dir: Path, budget_ms: float, alns_ms: float, max_epochs: int | None = None):
    cfg_base = NTNConfig(num_rings_hex=10, m_dl=64, m_ul=64, gamma_min_deg=6.5, fairness_weight=0)
    ids, base_grid = build_313_base(cfg_base, 0.50)
    epochs = REP_EPOCHS if max_epochs is None else REP_EPOCHS[:max_epochs]
    rows = []
    for dim, param, value, overrides in sensitivity_variants():
        cfg = replace(cfg_base, **overrides)
        load_scale = float(value) if dim == "load" else 0.50
        for epoch_idx, (start_s, cycles) in enumerate(epochs):
            start = perf_counter()
            sc = build_313_scenario(cfg, ids, base_grid, start_s, cycles, epoch_idx, load_scale)
            geometry_ms = 1000 * (perf_counter() - start)
            reserve = min(1.0, BASE_RATIO * cycles / max(1, cycles - 3))
            for method, sol, elapsed, meta in steady_methods(sc, cycles, epoch_idx, reserve, geometry_ms,
                                                             budget_ms, alns_ms):
                rows.append(evaluate_solution(sc, sol, cycles, method, dim, param, value, epoch_idx, elapsed, meta))
            print(f"{dim}={value} epoch {epoch_idx} ({sc.num_beams} beams) done", flush=True)
    write_csv(output_dir / "sensitivity_313.csv", rows)
    summary = summarize(rows)
    write_csv(output_dir / "sensitivity_summary.csv", summary)
    return rows, summary


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    keys = dict.fromkeys((r["dimension"], r["parameter"], r["value"], r["method"]) for r in rows).keys()
    for dim, param, value, method in keys:
        subset = [r for r in rows if r["dimension"] == dim and r["parameter"] == param
                  and r["value"] == value and r["method"] == method]
        out.append({
            "dimension": dim, "parameter": param, "value": value, "method": method,
            "epochs": len(subset),
            "admitted_rate": np.mean([r["admitted"] for r in subset]),
            "mean_net_mbps": float(np.mean([r["net_mbps"] for r in subset])),
            "mean_min_beam_pct": float(np.mean([r["minimum_eligible_beam_pct"] for r in subset])),
            "min_min_beam_pct": float(np.min([r["minimum_eligible_beam_pct"] for r in subset])),
            "mean_solve_ms": float(np.mean([r["solve_ms"] for r in subset])),
            "deadline_misses": sum(r["deadline_missed"] for r in subset),
            "total_swaps": int(sum(r.get("swaps", 0) for r in subset)),
        })
    return out


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(col for row in rows for col in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run_exact_small(output_dir: Path, exact_time_s: float):
    cfg = NTNConfig(num_rings_hex=1, scs_khz=15, cycle_slots=20, m_dl=2, m_ul=2, gamma_min_deg=6.5,
                    k1_candidates=(1, 2, 3, 4), k2_candidates=(1, 2, 3, 4, 5, 6),
                    fairness_weight=0, lambda_energy=0)
    rows = []
    for scale in (0.50, 0.75, 1.0):
        start = perf_counter()
        sc = build_ntn_scenario(cfg, sat_time_s=-0.5, pass_offset_y_km=0,
                                demand_scale_dl=scale, demand_scale_ul=0.65 * scale)
        geometry_ms = 1000 * (perf_counter() - start)
        cycles = 1
        for method, sol, elapsed, meta in steady_methods(sc, cycles, 0, BASE_RATIO, geometry_ms, 1000, 300):
            rows.append(evaluate_solution(sc, sol, cycles, method, "small", "load_scale", scale, 0, elapsed, meta))
        started = perf_counter()
        milp_sol = solve_milp(sc, time_limit_s=exact_time_s, mip_rel_gap=0,
                              min_beam_service_ratio=BASE_RATIO)
        choose_best(sc, [("milp", milp_sol)])
        elapsed = geometry_ms + 1000 * (perf_counter() - started)
        row = evaluate_solution(sc, milp_sol, cycles, "exact_milp", "small", "load_scale", scale, 0, elapsed)
        row["geometry_ms"] = geometry_ms
        row["milp_status"] = milp_sol.status
        row["upper_bound_obj"] = milp_sol.upper_bound
        rows.append(row)
        print(f"exact small scale={scale}: milp {milp_sol.status}", flush=True)
    write_csv(output_dir / "sensitivity_exact_small.csv", rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--budget-ms", type=float, default=1000.0)
    parser.add_argument("--lns-ms", "--alns-ms", type=float, default=250.0)
    parser.add_argument("--exact-time-s", type=float, default=5.0)
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--skip-exact", action="store_true")
    parser.add_argument("--max-epochs", type=int, default=None)
    args = parser.parse_args()
    if args.budget_ms <= 0 or args.lns_ms <= 0 or args.exact_time_s <= 0:
        parser.error("time budgets must be positive")
    if not args.skip_sensitivity:
        rows, summary = run_sensitivity(args.output_dir, args.budget_ms, args.lns_ms, args.max_epochs)
        print(f"Wrote {len(rows)} sensitivity rows to {args.output_dir / 'sensitivity_313.csv'}")
    if not args.skip_exact:
        run_exact_small(args.output_dir, args.exact_time_s)
        print(f"Wrote exact small benchmarks to {args.output_dir / 'sensitivity_exact_small.csv'}")


if __name__ == "__main__":
    main()
