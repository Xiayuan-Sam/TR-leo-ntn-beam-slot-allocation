"""Compare scheduling methods under the fixed 30% minimum beam service floor."""

import argparse
import csv
import math
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from heuristic_solver import solve_min_service_greedy, warm_start_repair
from milp_solver import solve_milp
from ntn_geometry import INTERFERENCE_TOL, NTNConfig, NTNScenario, build_ntn_scenario
from run_full_pass_experiment import (MIN_BEAM_SERVICE_RATIO, plot_pass, print_summary, run_full_pass,
                                      traffic_inputs)
from verifier import verify_schedule


def illumination_sets(beams: int, capacity: int) -> np.ndarray:
    subsets = [group for size in range(1, capacity + 1) for group in combinations(range(beams), size)]
    sets = np.zeros((len(subsets), beams), dtype=bool)
    for i, group in enumerate(subsets):
        sets[i, list(group)] = True
    return sets


def throughput_upper_bound(sc: NTNScenario, sets: np.ndarray, ratio: float) -> float:
    """Bound per-cycle payload using fractional durations of feasible illumination sets."""
    demands, rates = traffic_inputs(sc)
    beams, slots = sc.num_beams, sc.num_slots
    cfg = sc.config
    left, right = np.asarray(sc.interference_edges, dtype=int).reshape(-1, 2).T
    compatible = sets[~(sets[:, left] & sets[:, right]).any(axis=1)]
    counts = compatible.sum(axis=1)
    direction_sets = []
    for weights, limit, cap in ((sc.interference_dl, cfg.interference_limit_dl, cfg.m_dl),
                                (sc.interference_ul, cfg.interference_limit_ul, cfg.m_ul)):
        usable = compatible[counts <= cap]
        if weights is not None:
            allowed = (usable @ weights.T <= limit + INTERFERENCE_TOL) | ~usable
            usable = usable[allowed.all(axis=1)]
        direction_sets.append(usable.T)

    variables = 2 * beams + sum(p.shape[1] for p in direction_sets)
    rows = np.zeros((4 * beams + 2, variables))
    rhs = np.zeros(4 * beams + 2)
    beams_idx = np.arange(beams)
    col = 2 * beams
    for d, (patterns, common) in enumerate(zip(direction_sets, (cfg.n_dl_com, cfg.n_ul_com))):
        group = slice(col, col + patterns.shape[1])
        airtime = slice(d * beams, (d + 1) * beams)
        rows[d * beams + beams_idx, 2 * beams_idx + d] = np.divide(
            1.0, rates[:, d], out=np.zeros(beams), where=rates[:, d] > 0)
        rows[airtime, group] = -patterns.astype(float)
        rhs[airtime] = -common
        rows[3 * beams + d, group] = 1
        rhs[3 * beams + d] = slots
        rows[3 * beams + 2:, group] = patterns
        col += patterns.shape[1]
    for b, beam in enumerate(sc.beams):
        rows[2 * beams + b, 2 * b:2 * b + 2] = -1
        rhs[2 * beams + b] = -ratio * demands[b].sum()
        # Any one cyclic guard offset pairs every DL slot with exactly one UL slot.
        rhs[3 * beams + 2 + b] = slots if cfg.cyclic and beam.guard_band else 2 * slots

    objective = np.zeros(variables)
    objective[:2 * beams] = -1
    bounds = [(0, demand if rate > 0 else 0) for demand, rate in zip(demands.flat, rates.flat)]
    bounds += [(0, None)] * (variables - 2 * beams)
    result = linprog(objective, A_ub=rows, b_ub=rhs, bounds=bounds, method="highs")
    if not result.success:
        raise RuntimeError(f"Failed to compute throughput upper bound in epoch {sc.epoch_id}: {result.message}")
    return float(-result.fun)


def add_pass_bounds(rows: list[dict], cfg: NTNConfig) -> float:
    reference = build_ntn_scenario(replace(cfg, epoch_duration_s=0), sat_time_s=0, pass_offset_y_km=0)
    demands, _ = traffic_inputs(reference)
    sets = illumination_sets(reference.num_beams, max(cfg.m_dl, cfg.m_ul))
    cycle_ms = cfg.cycle_slots * cfg.t_slot_ms
    bounds = {}
    upper_payload, total_time_ms = 0.0, 0.0
    for row in rows:
        if row["epoch"] not in bounds:
            sc = build_ntn_scenario(replace(cfg, epoch_duration_s=row["cycles"] * cycle_ms / 1000),
                                    sat_time_s=row["start_s"], epoch_id=row["epoch"], pass_offset_y_km=0,
                                    custom_demands=tuple(demands.T))
            upper_kbits = throughput_upper_bound(sc, sets, MIN_BEAM_SERVICE_RATIO)
            bounds[row["epoch"]] = upper_kbits / cycle_ms
            upper_payload += upper_kbits * row["cycles"]
            total_time_ms += cycle_ms * row["cycles"]
        bound_mbps = bounds[row["epoch"]]
        row["steady_goodput_upper_bound_mbps"] = bound_mbps
        if row["service_floor_met"] and row["net_mbps"] > bound_mbps + 1e-6:
            raise RuntimeError("Measured net goodput exceeds its upper bound.")
    return upper_payload / total_time_ms


def exact_benchmarks(time_limit_s: float) -> list[dict]:
    cfg = NTNConfig(num_rings_hex=1, scs_khz=15, cycle_slots=20, m_dl=2, m_ul=2, gamma_min_deg=6.5,
                    k1_candidates=(1, 2, 3, 4), k2_candidates=(1, 2, 3, 4, 5, 6),
                    fairness_weight=0, lambda_energy=0)
    rows = []
    for scale in (0.50, 0.75):
        sc = build_ntn_scenario(cfg, sat_time_s=-0.5, pass_offset_y_km=0,
                                demand_scale_dl=scale, demand_scale_ul=0.65 * scale)
        demands, _ = traffic_inputs(sc)
        previous = build_ntn_scenario(cfg, sat_time_s=-1.5, pass_offset_y_km=0, custom_demands=tuple(demands.T))
        cold = solve_min_service_greedy(sc, MIN_BEAM_SERVICE_RATIO, seed=42)
        old = solve_min_service_greedy(previous, MIN_BEAM_SERVICE_RATIO, seed=41)
        warm = warm_start_repair(sc, old, seed=42, previous_scenario=previous)
        solver = solve_milp(sc, time_limit_s=time_limit_s, mip_rel_gap=0,
                            min_beam_service_ratio=MIN_BEAM_SERVICE_RATIO)
        reports = [verify_schedule(sc, sol, min_beam_service_ratio=MIN_BEAM_SERVICE_RATIO)
                   for sol in (cold, warm, solver)]
        cycle_ms = cfg.cycle_slots * cfg.t_slot_ms
        best = max((rep.objective for rep in reports[:2] if rep.feasible), default=None)
        milp_report = reports[-1]
        bound = solver.upper_bound
        optimal = milp_report.feasible and bound is not None and abs(milp_report.objective - bound) < 1e-6
        lower = milp_report.objective if milp_report.feasible else None
        rows.append({
            "demand_scale": scale, "beams": sc.num_beams, "service_floor_pct": 100 * MIN_BEAM_SERVICE_RATIO,
            "cold_greedy_mbps": reports[0].objective / cycle_ms if reports[0].feasible else None,
            "warm_cold_mbps": best / cycle_ms if best is not None else None,
            "milp_incumbent_mbps": lower / cycle_ms if lower is not None else None,
            "milp_upper_bound_mbps": bound / cycle_ms if bound is not None else None,
            "milp_certified_optimal": int(optimal),
            "candidate_gap_to_optimum_pct": 100 * (1 - best / lower) if optimal and best is not None and lower else None,
            "cold_solve_ms": 1000 * cold.solve_time_s,
            "warm_and_cold_solve_ms": 1000 * (cold.solve_time_s + warm.solve_time_s),
            "milp_solve_ms": 1000 * solver.solve_time_s, "milp_status": solver.status,
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--milp-time-s", type=float, default=10, help="HiGHS limit per small steady instance")
    args = parser.parse_args()
    if not math.isfinite(args.milp_time_s) or args.milp_time_s <= 0:
        parser.error("MILP time limit must be finite and positive")
    rows, info = run_full_pass(0, args.milp_time_s, min_beam_service_ratio=MIN_BEAM_SERVICE_RATIO,
                               compare_cold=True)
    bound = add_pass_bounds(rows, info["cfg"])
    exact_rows = exact_benchmarks(args.milp_time_s)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "min_service_same_floor.csv", rows)
    write_csv(args.output_dir / "min_service_exact.csv", exact_rows)
    plot_pass(rows, info, args.output_dir / "min_service_same_floor.png")
    print_summary(rows, info)
    print(f"Full-arc throughput upper bound: {bound:.2f} Mbit/s")
    print(f"Certified small steady optima: {sum(r['milp_certified_optimal'] for r in exact_rows)}/{len(exact_rows)}")


if __name__ == "__main__":
    main()
