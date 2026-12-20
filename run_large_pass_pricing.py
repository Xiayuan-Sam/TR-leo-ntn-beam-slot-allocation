"""Test certified interference-pattern upper bounds at five epochs of the 313-beam pass."""

import argparse
import csv
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix, lil_matrix

from heuristic_solver import solve_min_service_greedy
from ntn_geometry import (INTERFERENCE_TOL, NTNConfig, NTNScenario, R_EARTH_KM,
                          build_ntn_scenario, psi_from_elevation)
from run_full_pass_experiment import MIN_BEAM_SERVICE_RATIO, epoch_edges, traffic_inputs
from run_large_pass_experiment import airtime_bound, c9_cardinality
from verifier import verify_schedule


def pricing_constraints(sc: NTNScenario, direction: int) -> tuple[LinearConstraint, int]:
    """Use the actual pairwise and aggregate interference model for a simultaneous set."""
    weights = (sc.interference_dl, sc.interference_ul)[direction]
    limit = (sc.config.interference_limit_dl, sc.config.interference_limit_ul)[direction] + INTERFERENCE_TOL
    hardware = (sc.config.m_dl, sc.config.m_ul)[direction]
    cap = c9_cardinality(sc, weights, limit, hardware)
    beams = sc.num_beams
    g = lil_matrix((1 + len(sc.cliques) + beams, beams))
    g[0, :] = 1
    upper = [cap]
    for clique in sc.cliques:
        g[len(upper), clique] = 1
        upper.append(1)
    slack = np.maximum(0, np.sort(weights, axis=1)[:, -cap:].sum(axis=1) - limit)
    for b in range(beams):
        g[len(upper), :] = weights[b]
        g[len(upper), b] = slack[b]
        upper.append(limit + slack[b])
    return LinearConstraint(g.tocsr(), -np.inf, np.array(upper)), cap


def price(weights: np.ndarray, constraint: LinearConstraint, cap: int,
          limit_s: float) -> tuple[tuple[int, ...], float]:
    """Return a checked column and a certified upper bound on its pricing objective."""
    useful = weights > 0
    trivial_bound = float(np.sort(np.maximum(weights, 0))[-cap:].sum())
    if not useful.any():
        return (), 0.0
    result = milp(-weights, integrality=np.ones(len(weights)), bounds=Bounds(0, useful.astype(float)),
                  constraints=constraint, options={"time_limit": limit_s, "mip_rel_gap": 0})
    if result.x is None:
        chosen = ()
    else:
        vector = np.rint(result.x)
        chosen = tuple(np.flatnonzero(vector)) if np.all(constraint.A @ vector <= constraint.ub + 1e-9) else ()
    dual = getattr(result, "mip_dual_bound", None)
    if dual is None or not math.isfinite(dual):
        return chosen, trivial_bound
    return chosen, min(trivial_bound, max(0, -float(dual) + 1e-6))


def restricted_master(sc: NTNScenario, patterns: list[set[tuple[int, ...]]]):
    demand, rates = traffic_inputs(sc)
    beams, slots = sc.num_beams, sc.num_slots
    variables = 2 * beams + sum(map(len, patterns))
    g = lil_matrix((4 * beams + 2, variables))
    upper = np.zeros(g.shape[0])
    for b, beam in enumerate(sc.beams):
        for direction in (0, 1):
            g[direction * beams + b, 2 * b + direction] = 1 / rates[b, direction]
        g[2 * beams + b, 2 * b:2 * b + 2] = -1
        upper[2 * beams + b] = -MIN_BEAM_SERVICE_RATIO * demand[b].sum()
        upper[3 * beams + 2 + b] = slots if sc.config.cyclic and beam.guard_band else 2 * slots
    column = 2 * beams
    for direction, common in enumerate((sc.config.n_dl_com, sc.config.n_ul_com)):
        upper[direction * beams:(direction + 1) * beams] = -common
        length_row = 3 * beams + direction
        upper[length_row] = slots
        for group in sorted(patterns[direction]):
            indices = np.asarray(group, dtype=int)
            g[direction * beams + indices, column] = -1
            g[3 * beams + 2 + indices, column] = 1
            g[length_row, column] = 1
            column += 1
    objective = np.zeros(variables)
    objective[:2 * beams] = -1
    bounds = [(0, v) for v in demand.flat] + [(0, None)] * (variables - 2 * beams)
    return linprog(objective, A_ub=csr_matrix(g), b_ub=upper, bounds=bounds, method="highs")


def bound_epoch(sc: NTNScenario, limits: float, rounds: int) -> tuple[float, float, float, int]:
    old_bound, _, _ = airtime_bound(sc)
    if old_bound is None:
        raise RuntimeError("The existing airtime relaxation is infeasible.")
    sol = solve_min_service_greedy(sc, MIN_BEAM_SERVICE_RATIO, seed=42 + sc.epoch_id, interleave=True)
    if not verify_schedule(sc, sol, min_beam_service_ratio=MIN_BEAM_SERVICE_RATIO).feasible:
        raise RuntimeError("Could not initialize pricing with a service-feasible pattern.")
    patterns = [{tuple(np.flatnonzero(x[:, t])) for t in range(sc.num_slots)} - {()}
                for x in (sol.x_dl, sol.x_ul)]
    constraints = [pricing_constraints(sc, d) for d in (0, 1)]
    best_bound = old_bound
    best_restricted = 0.0
    iterations = 0
    beams = sc.num_beams
    for _ in range(rounds):
        master = restricted_master(sc, patterns)
        if not master.success:
            raise RuntimeError(f"Restricted master failed in epoch {sc.epoch_id}: {master.message}")
        restricted = float(-master.fun)
        dual = -master.ineqlin.marginals
        time_prices = dual[3 * beams:3 * beams + 2]
        occupied_prices = dual[3 * beams + 2:]
        corrections = []
        incoming = []
        for d, (constraint, capacity) in enumerate(constraints):
            weights = dual[d * beams:(d + 1) * beams] - occupied_prices
            column, upper = price(weights, constraint, capacity, limits)
            corrections.append(max(0.0, upper - time_prices[d]))
            if column and float(weights[list(column)].sum()) > time_prices[d] + 1e-6:
                incoming.append((d, column))
        # Charging the certified pricing excess to each directional time row
        # makes the restricted dual feasible for every, including ungenerated, pattern.
        best_bound = min(best_bound, restricted + sc.num_slots * sum(corrections))
        best_restricted = max(best_restricted, restricted)
        iterations += 1
        if not incoming:
            break
        for d, column in incoming:
            patterns[d].add(column)
    return old_bound, best_bound, best_restricted, iterations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--price-time-s", type=float, default=1, help="HiGHS limit per directional pricing solve")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not math.isfinite(args.price_time_s) or args.price_time_s <= 0 or args.rounds < 1:
        parser.error("pricing time must be finite and positive, and rounds must be at least one")
    cfg = NTNConfig(num_rings_hex=10, m_dl=64, m_ul=64, gamma_min_deg=6.5, fairness_weight=0)
    ref = build_ntn_scenario(replace(cfg, epoch_duration_s=0), sat_time_s=0, pass_offset_y_km=0,
                             allow_partial_coverage=True, whole_beam_coverage=True)
    ids = [b.beam_id for b in ref.beams]
    samples = {7, 33, 62, 91, 117}
    grid = np.zeros((1 + 3 * cfg.num_rings_hex * (cfg.num_rings_hex + 1), 2))
    grid[ids] = 0.50 * traffic_inputs(ref)[0]
    rows = []
    cycle_ms = cfg.cycle_slots * cfg.t_slot_ms
    # Generate the default arc directly, independent of any previous solver run.
    edge = (psi_from_elevation(cfg.theta_min_deg, cfg.altitude_km)
            * (R_EARTH_KM + cfg.altitude_km) / cfg.orbital_velocity_km_s)
    edges = epoch_edges(edge, cycle_ms / 1000, cadence_s=2.0)
    for index in sorted(samples):
        begin, end = edges[index:index + 2]
        sc = build_ntn_scenario(replace(cfg, epoch_duration_s=(end - begin) * cycle_ms / 1000),
                                sat_time_s=begin * cycle_ms / 1000, epoch_id=index, pass_offset_y_km=0,
                                custom_demands=tuple(grid.T), allow_partial_coverage=True,
                                beam_ids=ids, whole_beam_coverage=True)
        old, upper, restricted, iterations = bound_epoch(sc, args.price_time_s, args.rounds)
        rows.append({"epoch": index, "mid_s": (begin + end) * cycle_ms / 2000, "beams": sc.num_beams,
                     "airtime_upper_mbps": old / cycle_ms, "certified_upper_mbps": upper / cycle_ms,
                     "restricted_relaxation_mbps": restricted / cycle_ms, "rounds": iterations})
        print(f"Epoch {index}: {old / cycle_ms:.2f} → {upper / cycle_ms:.2f} Mbit/s "
              f"certified upper bound, {iterations} rounds", flush=True)
    if {row["epoch"] for row in rows} != samples:
        raise RuntimeError("Incomplete pricing epochs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "large_pass_pricing_bounds.csv"
    temporary = output.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)


if __name__ == "__main__":
    main()
