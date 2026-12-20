"""Benchmark the fixed 313-beam grid over the grid-center 30°–90°–30° arc."""

import argparse
import csv
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

from budgeted_service_solver import improve_service_slots, prepare_service_quota
from heuristic_solver import solve_min_service_greedy, warm_start_repair
from ntn_geometry import (INTERFERENCE_TOL, NTNConfig, NTNScenario, R_EARTH_KM, build_ntn_scenario,
                          psi_from_elevation)
from run_full_pass_experiment import (MIN_BEAM_SERVICE_RATIO, EpochPlan, beam_service_ratios, epoch_edges,
                                      net_payload, pick_service_candidate, plot_pass, record_epoch, score_candidate,
                                      traffic_inputs)
from schedule_transition import PatternTransition, plan_pattern_transition
from verifier import ScheduleSolution, VerificationReport, verify_schedule


@dataclass
class Candidate:
    pattern: ScheduleSolution
    report: VerificationReport
    source: str
    solve_ms: float


@dataclass
class Epoch:
    scenario: NTNScenario
    cycles: int
    pool: list[Candidate] = field(default_factory=list)
    bridges: dict[tuple[int, int], tuple[PatternTransition, float]] = field(default_factory=dict)
    decisions: dict[str, tuple[int, EpochPlan]] = field(default_factory=dict)
    budget_stats: dict[str, dict] = field(default_factory=dict)
    geometry_s: float = 0.0

    def plan(self, index: int, bridge: PatternTransition, old: ScheduleSolution) -> EpochPlan:
        c = self.pool[index]
        return EpochPlan(self.scenario, self.cycles, c.pattern, c.report, bridge.first_new,
                         bridge.idle_slots, modified_boundary=(bridge.first_new is not c.pattern
                                                              or bridge.last_old is not old),
                         service_source=c.source)


def bridge_between(old: Epoch, i: int, new: Epoch, j: int) -> tuple[PatternTransition, float]:
    if (i, j) not in new.bridges:
        start = perf_counter()
        a, b = old.pool[i], new.pool[j]
        bridge = plan_pattern_transition(old.scenario, a.pattern, new.scenario, b.pattern,
                                         guard_alignment_slots=new.scenario.num_slots,
                                         verified_reports=(a.report, b.report))
        new.bridges[i, j] = bridge, 1000 * (perf_counter() - start)
    return new.bridges[i, j]


def c9_cardinality(sc: NTNScenario, weights: np.ndarray, limit: float, capacity: int) -> int:
    """Upper bound concurrency by the number of beams that could belong to a set of each size."""
    compatible = weights.copy()
    np.fill_diagonal(compatible, np.inf)
    for a, b in sc.interference_edges:
        compatible[a, b] = compatible[b, a] = np.inf
    allowed = np.cumsum(np.sort(compatible, axis=1), axis=1) <= limit + INTERFERENCE_TOL
    return next((k for k in range(min(capacity, sc.num_beams), 1, -1)
                 if np.count_nonzero(allowed[:, k - 2]) >= k), 1)


def airtime_bound(sc: NTNScenario) -> tuple[float | None, int, int]:
    """Relax the full slot model to directional airtime with C1/C2/C3/C4/C9 necessary limits and C10."""
    demands, rates = traffic_inputs(sc)
    beams, slots, cfg = sc.num_beams, sc.num_slots, sc.config
    caps = (c9_cardinality(sc, sc.interference_dl, cfg.interference_limit_dl, cfg.m_dl),
            c9_cardinality(sc, sc.interference_ul, cfg.interference_limit_ul, cfg.m_ul))
    common = (cfg.n_dl_com, cfg.n_ul_com)
    rows = lil_matrix((2 * beams + 2 * (1 + len(sc.cliques)), 2 * beams))
    rhs = []
    for b, beam in enumerate(sc.beams):
        rows[2 * b, 2 * b:2 * b + 2] = -1
        rhs.append(-MIN_BEAM_SERVICE_RATIO * demands[b].sum())
        rows[2 * b + 1, 2 * b:2 * b + 2] = 1 / rates[b]
        rhs.append((slots if cfg.cyclic and beam.guard_band else 2 * slots) - sum(common))
    for d, cap in enumerate(caps):
        for indices, available in [(list(range(beams)), slots * cap), *((c, slots) for c in sc.cliques)]:
            indices = np.asarray(indices)
            rows[len(rhs), 2 * indices + d] = 1 / rates[indices, d]
            rhs.append(available - len(indices) * common[d])
    result = linprog(-np.ones(2 * beams), A_ub=rows.tocsr(), b_ub=rhs,
                     bounds=[(0, demand) for demand in demands.flat], method="highs")
    if result.status == 2:
        return None, *caps
    if not result.success:
        raise RuntimeError(f"Airtime relaxation failed: {result.message}")
    return float(-result.fun), *caps


def choose_online(old: Epoch, new: Epoch, method: str, reserve: float,
                  geometry_s: float = 0.0) -> tuple[int, EpochPlan]:
    start = perf_counter()
    if method in old.decisions:
        old_id, previous = old.decisions[method]
    else:
        old_id, previous = 0, None
    old_pattern = old.pool[old_id].pattern
    sc = new.scenario
    indices, plans, scores = [], [], []

    def add(pattern: ScheduleSolution, source: str, started: float) -> int:
        report = verify_schedule(sc, pattern)
        if not report.feasible:
            raise RuntimeError(f"Epoch {sc.epoch_id}, {source}: {report.violations}")
        new.pool.append(Candidate(pattern, report, source, 1000 * (perf_counter() - started)))
        return len(new.pool) - 1

    def consider(index: int) -> None:
        bridge, _ = bridge_between(old, old_id, new, index)
        plan = new.plan(index, bridge, old_pattern)
        indices.append(index)
        plans.append(plan)
        scores.append(score_candidate(plan, bridge, previous, per_beam=True))

    if method == "min_service" and previous:
        started = perf_counter()
        warm = warm_start_repair(sc, old_pattern, seed=42 + sc.epoch_id, previous_scenario=old.scenario)
        consider(add(warm, "warm", started))

    floor_pct = 100 * MIN_BEAM_SERVICE_RATIO
    interleaved_methods = ("reuse_service", "interleaved_service", "multistart_service")
    if method in interleaved_methods:
        seeds = (42 + sc.epoch_id, 42 + sc.epoch_id + 1000) if method == "multistart_service" else (42 + sc.epoch_id,)
        for seed in seeds:
            for uplink_first in (False, True):
                started = perf_counter()
                candidate = solve_min_service_greedy(sc, reserve, seed=seed,
                                                     interleave=True, uplink_first=uplink_first)
                source = f"interleaved_{'ul' if uplink_first else 'dl'}_{seed}"
                consider(add(candidate, source, started))

    if method not in interleaved_methods or not pick_service_candidate(scores, floor_pct)[1]:
        for retry in range(5):
            source = "cold" if retry == 0 else f"cold_retry_{retry}"
            started = perf_counter()
            candidate = solve_min_service_greedy(sc, reserve, seed=42 + sc.epoch_id + 1000 * retry)
            consider(add(candidate, source, started))
            if pick_service_candidate(scores, floor_pct)[1]:
                break
    winner, admitted = pick_service_candidate(scores, floor_pct)
    selected = plans[winner]
    selected.transition_ms = sum(new.bridges[old_id, i][1] for i in indices)
    selected.solve_ms = 1000 * (geometry_s + perf_counter() - start) - selected.transition_ms
    selected.service_admitted = admitted
    selected.projected_min_pct = scores[winner][1]
    return indices[winner], selected


def choose_budgeted(old: Epoch, new: Epoch, method: str, reserve: float, budget_ms: float,
                    geometry_s: float) -> tuple[int, EpochPlan]:
    """Keep a checked incumbent and bound optional residual and exchange searches by time."""
    start = perf_counter()
    sc = new.scenario
    limit = min(budget_ms / 1000, sc.config.epoch_duration_s)
    deadline = start + max(0.0, limit - geometry_s)
    old_id, previous = old.decisions.get(method, (0, None))
    old_pattern = old.pool[old_id].pattern
    indices, plans, scores, states = [], [], [], []
    check_times = []
    quota = prepare_service_quota(sc, reserve, seed=42 + sc.epoch_id)

    def consider(state, source: str) -> None:
        begin = perf_counter()
        sol = state.to_solution(source, 0, ack_certificate=True) if state is not None else solve_min_service_greedy(
            sc, reserve, seed=42 + sc.epoch_id)
        report = verify_schedule(sc, sol)
        if not report.feasible:
            raise RuntimeError(f"Epoch {sc.epoch_id}, {source}: {report.violations}")
        index = len(new.pool)
        new.pool.append(Candidate(sol, report, source, 0.0))
        bridge, _ = bridge_between(old, old_id, new, index)
        plan = new.plan(index, bridge, old_pattern)
        indices.append(index)
        plans.append(plan)
        states.append(state)
        scores.append(score_candidate(plan, bridge, previous, per_beam=True))
        check_times.append(perf_counter() - begin)

    def work_deadline() -> float:
        return deadline - (max(check_times, default=0.055) * 1.5 + 0.025)

    floor_pct = 100 * MIN_BEAM_SERVICE_RATIO
    # Both arms start from the identical DL-first construction. Complete the
    # mandatory incumbent even if the timing target is too short, and log misses.
    seed = quota.seed(False, float("inf"), interference_margin=True)
    consider(quota.finish(seed, False, float("inf"), interference_margin=True), "dynamic_dl")
    winner, admitted = pick_service_candidate(scores, floor_pct)
    if not admitted and work_deadline() > perf_counter():
        seed = quota.seed(True, work_deadline(), interference_margin=True)
        state = quota.finish(seed, True, work_deadline(), interference_margin=True) if seed is not None else None
        if state is not None and perf_counter() < work_deadline():
            consider(state, "dynamic_ul")
            winner, admitted = pick_service_candidate(scores, floor_pct)

    if not admitted and perf_counter() < work_deadline():
        consider(None, "cold_fallback")
        winner, admitted = pick_service_candidate(scores, floor_pct)

    initial = new.pool[indices[winner]]
    if method == "local_service":
        control = new.pool[new.decisions["budget_service"][0]]
        for key in ("x_dl", "x_ul", "c_dl", "c_ul", "d_pdsch", "u_pusch", "ack_slots"):
            if not np.array_equal(getattr(initial.pattern, key), getattr(control.pattern, key)):
                raise RuntimeError(f"Unmatched exchange ablation at epoch {sc.epoch_id}: {key}")
    swaps = 0
    if method == "local_service" and admitted and states[winner] is not None and work_deadline() > perf_counter():
        state, swaps = improve_service_slots(states[winner], quota, work_deadline())
        if swaps and perf_counter() + 1.15 * max(check_times) < deadline:
            consider(state, "slot_exchange")
            winner, admitted = pick_service_candidate(scores, floor_pct)
    selected = plans[winner]
    selected.transition_ms = sum(new.bridges[old_id, index][1] for index in indices)
    elapsed = 1000 * (geometry_s + perf_counter() - start)
    selected.solve_ms = elapsed - selected.transition_ms
    selected.service_admitted = admitted
    selected.projected_min_pct = scores[winner][1]
    new.budget_stats[method] = {
        "online_limit_ms": 1000 * limit, "geometry_ms": 1000 * geometry_s,
        "initial_source": initial.source, "exchanges_found": swaps, "verified_candidates": len(indices),
        "slot_exchange_verified": int(any(p.service_source == "slot_exchange" for p in plans)),
    }
    return indices[winner], selected


def optimal_candidate_path(layers: list[Epoch]) -> tuple[list[int], int]:
    """Exactly optimize the recorded candidate pool, enforcing net service after both transitions."""
    states = {(0, j): (0, 0.0) for j in range(len(layers[1].pool))}
    parents = []
    for old, epoch, following in zip(layers, layers[1:], layers[2:]):
        expanded, parent = {}, {}
        for (left, here), (negative_misses, sum_payload) in states.items():
            entering, _ = bridge_between(old, left, epoch, here)
            plan = epoch.plan(here, entering, old.pool[left].pattern)
            for right in range(len(following.pool)):
                outgoing, _ = bridge_between(epoch, here, following, right)
                delivered, offered = net_payload(plan, outgoing.last_old)
                met = np.all(beam_service_ratios(delivered, offered) + 1e-9 >= MIN_BEAM_SERVICE_RATIO)
                value = (negative_misses - int(not met), sum_payload + float(delivered.sum()))
                state = here, right
                if state not in expanded or value > expanded[state]:
                    expanded[state], parent[state] = value, left
        states = expanded
        parents.append(parent)
    state = max(states, key=states.get)
    misses = -states[state][0]
    path = []
    for parent in reversed(parents):
        here, right = state
        path.append(here)
        state = parent[state], here
    return list(reversed(path)), misses


def run(cadence_s: float, load_scale: float, *, optimize: bool = False,
        budget_ms: float | None = None, methods_override: tuple[str, ...] | None = None,
        include_candidate_optimal: bool = True) -> tuple[list[dict], dict, float]:
    cfg = NTNConfig(num_rings_hex=10, m_dl=64, m_ul=64, gamma_min_deg=6.5, fairness_weight=0)
    edge = psi_from_elevation(cfg.theta_min_deg, cfg.altitude_km) * (R_EARTH_KM + cfg.altitude_km) / cfg.orbital_velocity_km_s
    cycle_s = cfg.cycle_slots * cfg.t_slot_ms / 1000
    edges = epoch_edges(edge, cycle_s, cadence_s)
    ref = build_ntn_scenario(replace(cfg, epoch_duration_s=0), sat_time_s=0, pass_offset_y_km=0,
                             allow_partial_coverage=True, whole_beam_coverage=True)
    ids = [b.beam_id for b in ref.beams]
    assert len(ids) == 313
    grid = np.zeros((1 + 3 * cfg.num_rings_hex * (cfg.num_rings_hex + 1), 2))
    grid[ids] = load_scale * traffic_inputs(ref)[0]
    grid_demand = float(grid.sum())
    empty_sc = replace(ref, beams=[], interference_edges=[], cliques=[], interference_dl=None, interference_ul=None)
    empty = ScheduleSolution("Outside pass", *(np.zeros((0, cfg.cycle_slots), dtype=np.int8) for _ in range(6)))
    outside = Epoch(empty_sc, 0, [Candidate(empty, verify_schedule(empty_sc, empty), "outside", 0)])
    layers = [outside]
    bound_by_epoch = {}
    if budget_ms is not None:
        methods = online_methods = ("budget_service", "local_service")
    else:
        if methods_override is not None:
            online_methods = tuple(methods_override)
        else:
            online_methods = ("cold_service", "min_service", "reuse_service") if optimize else ("cold_service", "min_service")
        methods = (*online_methods, "candidate_optimal") if include_candidate_optimal else online_methods
    print(f"313-beam grid, center arc {-edge:.3f} to {edge:.3f} s, {len(edges)-1} epochs", flush=True)
    for i, (begin, end) in enumerate(zip(edges, edges[1:])):
        cycles = end - begin
        started = perf_counter()
        sc = build_ntn_scenario(replace(cfg, epoch_duration_s=cycles * cycle_s),
                                sat_time_s=begin * cycle_s, epoch_id=i, pass_offset_y_km=0,
                                custom_demands=tuple(grid.T), allow_partial_coverage=True,
                                beam_ids=ids, whole_beam_coverage=True)
        geometry_s = perf_counter() - started
        epoch = Epoch(sc, cycles, geometry_s=geometry_s)
        bound_by_epoch[i] = airtime_bound(sc)
        for method in online_methods:
            reserve = min(1.0, MIN_BEAM_SERVICE_RATIO * cycles / max(1, cycles - 3))
            if budget_ms is None:
                epoch.decisions[method] = choose_online(layers[-1], epoch, method, reserve, geometry_s)
            else:
                epoch.decisions[method] = choose_budgeted(layers[-1], epoch, method, reserve, budget_ms, geometry_s)
        layers.append(epoch)
        if i % 10 == 0 or i == len(edges) - 2:
            print(f"  epoch {i+1}/{len(edges)-1}, {sc.num_beams} fully covered, "
                  f"online methods admitted {sum(bool(p.service_admitted) for _, p in epoch.decisions.values())}"
                  f"/{len(online_methods)}", flush=True)
    # The final sentinel has its own incoming-boundary cache.
    layers.append(Epoch(empty_sc, 0, outside.pool))
    offline_s = 0.0
    if "candidate_optimal" in methods:
        started = perf_counter()
        print("Optimizing the stored candidate paths...", flush=True)
        path, misses = optimal_candidate_path(layers)
        offline_s = perf_counter() - started

    rows = []
    for method in methods:
        chosen = path if method == "candidate_optimal" else [e.decisions[method][0] for e in layers[1:-1]]
        all_indices = [0, *chosen, 0]
        for k, epoch in enumerate(layers[1:-1], 1):
            old, nxt = layers[k-1], layers[k+1]
            left, here, right = all_indices[k-1:k+2]
            entering, _ = bridge_between(old, left, epoch, here)
            outgoing, _ = bridge_between(epoch, here, nxt, right)
            plan = (epoch.plan(here, entering, old.pool[left].pattern) if method == "candidate_optimal"
                    else epoch.decisions[method][1])
            row = record_epoch(plan, outgoing.last_old, grid_demand, method, MIN_BEAM_SERVICE_RATIO)
            bound, cap_dl, cap_ul = bound_by_epoch[epoch.scenario.epoch_id]
            row["steady_goodput_upper_bound_mbps"] = None if bound is None else bound / (cfg.cycle_slots * cfg.t_slot_ms)
            if row["service_floor_met"] and (bound is None or row["net_mbps"] > row["steady_goodput_upper_bound_mbps"] + 1e-6):
                raise RuntimeError("Net goodput exceeds its service-constrained airtime bound.")
            row.update(candidates=len(epoch.pool), c9_capacity_upper_dl=cap_dl, c9_capacity_upper_ul=cap_ul,
                       peak_active_dl=int(plan.solution.x_dl.sum(axis=0).max(initial=0)),
                       peak_active_ul=int(plan.solution.x_ul.sum(axis=0).max(initial=0)),
                       load_scale=load_scale)
            if budget_ms is not None:
                row.update(epoch.budget_stats[method])
            if method != "candidate_optimal":
                row.setdefault("geometry_ms", 1000 * epoch.geometry_s)
                row.setdefault("online_limit_ms", min(1000, 1000 * epoch.scenario.config.epoch_duration_s))
                row["deadline_missed"] = int(row["solve_ms"] + row["transition_ms"] > row["online_limit_ms"])
            else:
                row.update(geometry_ms=None, online_limit_ms=None, deadline_missed=None)
            rows.append(row)
    if "candidate_optimal" in methods:
        assert misses == sum(1 - r["service_floor_met"] for r in rows if r["method"] == "candidate_optimal")
    info = {"edge_s": edge, "scheduled_edge_s": edges[-1] * cycle_s, "cfg": cfg,
            "grid_beams": 313, "methods": methods, "min_beam_service_ratio": MIN_BEAM_SERVICE_RATIO,
            "zenith_policy": None, "cadence_s": cadence_s}
    if budget_ms is not None:
        info["budget_ms"] = budget_ms
    return rows, info, offline_s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epoch-s", type=float, default=2.0, help="nominal scheduling epoch duration")
    parser.add_argument("--load-scale", type=float, default=0.50, help="fixed load multiplier on the zenith demand model")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--optimize", action="store_true", help="also compare interleaved selection with control reuse")
    modes.add_argument("--budget-ms", type=float, help="compare shared quota construction with and without bounded slot exchanges")
    parser.add_argument("--methods", type=str, default=None, help="comma-separated online methods for non-budget runs")
    parser.add_argument("--no-candidate-optimal", action="store_true", help="skip offline candidate-path optimization")
    parser.add_argument("--skip-plot", action="store_true", help="skip plot generation")
    parser.add_argument("--stem", type=str, default=None, help="output CSV/PNG stem")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not (math.isfinite(args.epoch_s) and 0.2 <= args.epoch_s <= 10):
        parser.error("epoch duration must be between 0.2 s and 10 s")
    if not (math.isfinite(args.load_scale) and args.load_scale > 0):
        parser.error("load scale must be finite and positive")
    if args.budget_ms is not None and (not math.isfinite(args.budget_ms) or args.budget_ms <= 0):
        parser.error("online time budget must be finite and positive")
    methods_override = tuple(m.strip() for m in args.methods.split(",") if m.strip()) if args.methods else None
    rows, info, offline_s = run(args.epoch_s, args.load_scale, optimize=args.optimize,
                                budget_ms=args.budget_ms, methods_override=methods_override,
                                include_candidate_optimal=not args.no_candidate_optimal)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.stem or ("full_pass_313_budget" if args.budget_ms is not None else ("full_pass_313_reuse" if args.optimize else "full_pass_313"))
    output = args.output_dir / stem
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if not args.skip_plot:
        plot_pass(rows, info, output.with_suffix(".png"))
    for method in info["methods"]:
        data = [r for r in rows if r["method"] == method]
        time_s = sum(r["end_s"] - r["start_s"] for r in data)
        delivered = sum(r["served_dl_kbits"] + r["served_ul_kbits"] for r in data)
        summary = (f"{method}: {delivered / time_s / 1000:.2f} Mbit/s, "
                   f"floor met {sum(r['service_floor_met'] for r in data)}/{len(data)}, "
                   f"lowest service {min(r['minimum_eligible_beam_pct'] for r in data):.2f}%, "
                   f"idle {sum(r['entry_idle_slots'] for r in data) * info['cfg'].t_slot_ms / 1000:.3f} s")
        if method == "candidate_optimal":
            print(f"{summary}, offline path search {offline_s:.2f} s")
        else:
            latency = [r["solve_ms"] + r["transition_ms"] for r in data]
            timing = f"online p95 {np.percentile(latency, 95):.0f} ms, max {max(latency):.0f} ms"
            if args.budget_ms is not None:
                timing += f", late {sum(t > r['online_limit_ms'] for t, r in zip(latency, data))}"
            print(f"{summary}, {timing}")
    reference = [row for row in rows if row["method"] == info["methods"][0]]
    if all(row["steady_goodput_upper_bound_mbps"] is not None for row in reference):
        value = np.average([row["steady_goodput_upper_bound_mbps"] for row in reference],
                           weights=[row["cycles"] for row in reference])
        print(f"Whole-arc global upper bound: {value:.2f} Mbit/s")
    else:
        print("The airtime relaxation has infeasible epochs under this load and service floor.")


if __name__ == "__main__":
    main()
