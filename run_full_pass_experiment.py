"""Compare schedulers over the all-19-beam plateau (worst-beam 30°–72.4°–30°)."""

import argparse
import csv
import math
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog

from heuristic_solver import (reoptimize_neighborhood, solve_fairness_candidate, solve_hybrid,
                              solve_min_service_greedy, solve_naive_greedy, warm_start_repair)
from ntn_geometry import NTNConfig, NTNScenario, R_EARTH_KM, build_ntn_scenario, psi_from_elevation
from schedule_transition import PatternTransition, drain_outgoing_pdsch, plan_pattern_transition
from verifier import ScheduleSolution, VerificationReport, verify_schedule


MIN_BEAM_SERVICE_RATIO = 0.30


@dataclass
class EpochPlan:
    scenario: NTNScenario
    cycles: int
    solution: ScheduleSolution
    report: VerificationReport
    first_cycle: ScheduleSolution
    idle_slots: int = 0
    transition_ms: float = 0.0
    modified_boundary: bool = False
    solve_ms: float = 0.0
    milp_attempted: bool = False
    milp_improved: bool = False
    fairness_trigger: bool = False
    fairness_source: str = ""
    projected_min_pct: float | None = None
    projected_retention_pct: float | None = None
    service_source: str = ""
    service_admitted: bool | None = None


@dataclass(frozen=True)
class ZenithPolicy:
    enter_deg: float = 75.0
    leave_deg: float = 72.0
    minimum_pct: float = 65.0
    net_retention: float = 0.99
    cooldown_epochs: int = 3
    repair_limit_s: float = 0.30


def center_elevation(time_s: float | np.ndarray, cfg: NTNConfig):
    radius = R_EARTH_KM + cfg.altitude_km
    angle = cfg.orbital_velocity_km_s / radius * np.asarray(time_s)
    return np.degrees(np.arctan2(radius * np.cos(angle) - R_EARTH_KM, radius * np.abs(np.sin(angle))))


def epoch_edges(edge_s: float, cycle_s: float, cadence_s: float = 1.0) -> list[int]:
    """Return cycle-aligned epoch boundaries, centered on the transit at t=0."""
    last_cycle = math.floor(edge_s / cycle_s)
    cadence = round(cadence_s / cycle_s)
    right = list(range(cadence // 2, last_cycle + 1, cadence))
    if last_cycle - right[-1] >= 3:
        right.append(last_cycle)
    else:
        right[-1] = last_cycle
    return [-n for n in reversed(right)] + right


def traffic_inputs(sc: NTNScenario) -> tuple[np.ndarray, np.ndarray]:
    demands = np.array([(b.demand_dl_kbits, b.demand_ul_kbits) for b in sc.beams], dtype=float).reshape(-1, 2)
    rates = np.array([(b.rate_dl_mbps_slot, b.rate_ul_mbps_slot) for b in sc.beams], dtype=float).reshape(-1, 2)
    return demands, rates


def cycle_payload(pattern: ScheduleSolution, demands: np.ndarray, rates: np.ndarray) -> np.ndarray:
    counts = np.column_stack((pattern.d_pdsch.sum(axis=1), pattern.u_pusch.sum(axis=1)))
    return np.minimum(demands, counts * rates)


def net_payload(plan: EpochPlan, last_cycle: ScheduleSolution) -> tuple[np.ndarray, np.ndarray]:
    sc = plan.scenario
    active_cycles = plan.cycles - plan.idle_slots // sc.num_slots
    if plan.idle_slots % sc.num_slots or active_cycles < 2:
        raise RuntimeError("Epoch requires cycle-aligned guards and separate entry and exit cycles.")
    demands, rates = traffic_inputs(sc)
    delivered = (cycle_payload(plan.first_cycle, demands, rates)
                 + (active_cycles - 2) * cycle_payload(plan.solution, demands, rates)
                 + cycle_payload(last_cycle, demands, rates))
    return delivered, plan.cycles * demands


def minimum_stream_pct(delivered: np.ndarray, offered: np.ndarray) -> float:
    active = offered > 0
    return 100 * float((delivered[active] / offered[active]).min(initial=1.0))


def beam_service_ratios(delivered: np.ndarray, offered: np.ndarray) -> np.ndarray:
    demand = offered.sum(axis=1)
    return np.divide(delivered.sum(axis=1), demand, out=np.ones(demand.shape), where=demand > 0)


def service_ratio_upper_bound(sc: NTNScenario) -> float:
    """Relax the slot model to directional airtime, retaining beam limits and interference cliques."""
    demands, rates = traffic_inputs(sc)
    beams = sc.num_beams
    duty = np.divide(1.0, rates, out=np.zeros_like(rates), where=rates > 0)
    rows, limits = [], []
    for b, demand in enumerate(demands.sum(axis=1)):
        row = np.zeros(2 * beams + 1)
        row[2 * b:2 * b + 2] = -1
        row[-1] = demand
        rows.append(row)
        limits.append(0)
    for d, capacity in enumerate((sc.config.m_dl, sc.config.m_ul)):
        row = np.zeros(2 * beams + 1)
        row[d:2 * beams:2] = duty[:, d]
        rows.append(row)
        limits.append(capacity * sc.num_slots)
        for clique in sc.cliques:
            row = np.zeros(2 * beams + 1)
            indices = np.asarray(clique, dtype=int)
            row[2 * indices + d] = duty[indices, d]
            rows.append(row)
            limits.append(sc.num_slots)
    bounds = [(0, demand if rate > 0 else 0) for demand, rate in zip(demands.flat, rates.flat)] + [(0, 1)]
    objective = np.zeros(2 * beams + 1)
    objective[-1] = -1
    relaxation = linprog(objective, A_ub=rows, b_ub=limits, bounds=bounds, method="highs")
    if not relaxation.success:
        raise RuntimeError(f"Failed to compute per-beam service upper bound: {relaxation.message}")
    return float(relaxation.x[-1])


def score_candidate(plan: EpochPlan, bridge: PatternTransition, previous: EpochPlan | None,
                    *, per_beam: bool = False) -> tuple[float, float]:
    """Project net payload using the actual entry and a reserved ACK drain at exit."""
    exit_cycle = drain_outgoing_pdsch(plan.solution, plan.report.ack_matches)
    delivered, offered = net_payload(plan, exit_cycle)
    removed_at_previous_exit = 0.0
    if previous:
        demands, rates = traffic_inputs(previous.scenario)
        removed_at_previous_exit = (cycle_payload(previous.solution, demands, rates)
                                    - cycle_payload(bridge.last_old, demands, rates)).sum()
    minimum_pct = (100 * float(beam_service_ratios(delivered, offered).min(initial=1.0))
                   if per_beam else minimum_stream_pct(delivered, offered))
    return float(delivered.sum() - removed_at_previous_exit), minimum_pct


def pick_fair_candidate(scores: list[tuple[float, float]], retention: float) -> int:
    """Rank by projected minimum satisfaction within the projected net payload budget."""
    best_net = max(net for net, _ in scores)
    floor = best_net - (1 - retention) * max(0.0, best_net)
    return max((i for i, (net, _) in enumerate(scores) if net >= floor),
               key=lambda i: (scores[i][1], scores[i][0]))


def pick_service_candidate(scores: list[tuple[float, float]], floor_pct: float) -> tuple[int, bool]:
    eligible = [i for i, (_, service) in enumerate(scores) if service + 1e-7 >= floor_pct]
    if eligible:
        return max(eligible, key=lambda i: scores[i]), True
    return max(range(len(scores)), key=lambda i: (scores[i][1], scores[i][0])), False


def record_epoch(plan: EpochPlan, last_cycle: ScheduleSolution, total_grid_demand: float, method: str,
                 service_floor: float | None = None) -> dict:
    sc, sol = plan.scenario, plan.solution
    active_cycles = plan.cycles - plan.idle_slots // sc.num_slots
    delivered, offered = net_payload(plan, last_cycle)
    dl, ul = delivered.sum(axis=0)
    demand = float(offered.sum())
    duration = sc.config.epoch_duration_s
    mid = sc.sat_time_s + duration / 2
    row = {
        "epoch": sc.epoch_id, "method": method, "start_s": sc.sat_time_s, "mid_s": mid,
        "end_s": sc.sat_time_s + duration, "center_elevation_deg": float(center_elevation(mid, sc.config)),
        "min_beam_elevation_deg": min(b.elev_deg for b in sc.beams),
        "visible_beams": sc.num_beams, "beam_ids": " ".join(str(b.beam_id) for b in sc.beams),
        "interference_edges": len(sc.interference_edges),
        "mean_guard_slots": float(np.mean([len(b.guard_band) for b in sc.beams])),
        "cycles": plan.cycles, "active_cycles": active_cycles, "entry_idle_slots": plan.idle_slots,
        "entry_modified": int(plan.modified_boundary),
        "omitted_dl_beam_slots": int(sol.d_pdsch.sum() - last_cycle.d_pdsch.sum()),
        "omitted_ul_beam_slots": int(sol.u_pusch.sum() - plan.first_cycle.u_pusch.sum()),
        "served_dl_kbits": float(dl), "served_ul_kbits": float(ul), "offered_eligible_kbits": demand,
        "offered_grid_kbits": plan.cycles * total_grid_demand,
        "net_mbps": (dl + ul) / duration / 1000,
        "eligible_satisfaction_pct": 100 * (dl + ul) / demand,
        "grid_satisfaction_pct": 100 * (dl + ul) / (plan.cycles * total_grid_demand),
        "minimum_eligible_stream_pct": minimum_stream_pct(delivered, offered),
        "steady_objective": plan.report.objective, "steady_fairness": plan.report.fairness_index,
        "peak_dl_interference": plan.report.peak_interference_dl, "peak_ul_interference": plan.report.peak_interference_ul,
        "solve_ms": plan.solve_ms, "transition_ms": plan.transition_ms,
        "milp_attempted": int(plan.milp_attempted), "milp_improved": int(plan.milp_improved),
        "fairness_trigger": int(plan.fairness_trigger), "fairness_source": plan.fairness_source,
        "projected_min_pct": plan.projected_min_pct, "projected_retention_pct": plan.projected_retention_pct,
    }
    if service_floor is not None:
        ratios = beam_service_ratios(delivered, offered)
        below = int(np.count_nonzero(ratios + 1e-9 < service_floor))
        if plan.service_admitted and below:
            raise RuntimeError("Realized service fell below the admitted per-beam bound.")
        row.update(minimum_eligible_beam_pct=100 * float(ratios.min(initial=1.0)),
                   beam_service_pct=" ".join(f"{100 * ratio:.8f}" for ratio in ratios),
                   service_floor_pct=100 * service_floor, beams_below_floor=below,
                   service_floor_met=int(below == 0), service_source=plan.service_source,
                   service_admitted=None if plan.service_admitted is None else int(plan.service_admitted))
    return row


def run_full_pass(milp_stride: int, milp_time_s: float, zenith_policy: ZenithPolicy | None = None,
                  *, min_beam_service_ratio: float | None = None, compare_cold: bool = False) -> tuple[list[dict], dict]:
    if min_beam_service_ratio is not None:
        if not 0 <= min_beam_service_ratio <= 1 or zenith_policy is not None:
            raise ValueError("Use a per-beam service ratio in [0, 1] separately from the legacy zenith policy.")
    if compare_cold and min_beam_service_ratio is None:
        raise ValueError("The matched cold baseline requires a per-beam service floor.")
    cfg = NTNConfig(num_rings_hex=2, gamma_min_deg=6.5, m_dl=4, m_ul=4)
    # Define the pass by the worst-elevation beam, not by the grid center, so that
    # every scheduled epoch serves all 19 beam positions at or above theta_min.
    grid_radius_km = 2 * math.sqrt(3) * cfg.beam_radius_km
    edge_s = ((psi_from_elevation(cfg.theta_min_deg, cfg.altitude_km) - grid_radius_km / R_EARTH_KM)
              * (R_EARTH_KM + cfg.altitude_km) / cfg.orbital_velocity_km_s)
    cycle_s = cfg.cycle_slots * cfg.t_slot_ms / 1000
    edges = epoch_edges(edge_s, cycle_s)
    reference = build_ntn_scenario(replace(cfg, epoch_duration_s=0), sat_time_s=0, pass_offset_y_km=0)
    demands = (np.array([b.demand_dl_kbits for b in reference.beams]),
               np.array([b.demand_ul_kbits for b in reference.beams]))
    grid_demand = float(demands[0].sum() + demands[1].sum())
    outside = replace(reference, beams=[], interference_edges=[], cliques=[], interference_dl=None, interference_ul=None)
    empty = ScheduleSolution("Outside pass", *(np.zeros((0, cfg.cycle_slots), dtype=np.int8) for _ in range(6)))
    pending: dict[str, EpochPlan] = {}
    rows = []
    methods = ("greedy", "proposed", "fair_zenith") if zenith_policy else ("greedy", "proposed")
    if compare_cold:
        methods = ("cold_service", "min_service")
    elif min_beam_service_ratio is not None:
        methods += ("min_service",)
    fair_zone = False
    fair_zone_started = False
    low_epochs = 0
    last_refresh = -math.inf
    service_bounds = {}
    print(f"Worst-beam visibility from {-edge_s:.6f} to {edge_s:.6f} s, {len(edges) - 1} scheduling epochs",
          flush=True)

    for index, (begin, end) in enumerate(zip(edges, edges[1:])):
        cycles = end - begin
        sc = build_ntn_scenario(replace(cfg, epoch_duration_s=cycles * cycle_s), sat_time_s=begin * cycle_s,
                                epoch_id=index, pass_offset_y_km=0, custom_demands=demands,
                                allow_partial_coverage=True)
        if not sc.num_beams:
            raise RuntimeError("All grid beams should be visible throughout this worst-beam-defined arc.")
        if min_beam_service_ratio is not None:
            service_bounds[index] = service_ratio_upper_bound(sc)
        entered_zone = False
        if zenith_policy:
            elevation = float(center_elevation((begin + end) * cycle_s / 2, cfg))
            entered_zone = not fair_zone and elevation >= zenith_policy.enter_deg
            fair_zone = entered_zone or (fair_zone and elevation >= zenith_policy.leave_deg)
            fair_zone_started |= entered_zone
            if not fair_zone:
                low_epochs = 0
        for method in methods:
            prev = pending.get(method)
            if method == "fair_zenith" and not fair_zone_started:
                # Share the original method's history until the policies diverge.
                if prev:
                    rows.append(record_epoch(prev, proposed_bridge.last_old, grid_demand, method))
                pending[method] = replace(pending["proposed"])
                continue
            old_sc, old = (prev.scenario, prev.solution) if prev else (outside, empty)
            t0 = perf_counter()
            transition_ms = 0.0
            attempt = improved = False
            focus = method == "fair_zenith" and fair_zone and prev is not None

            def make_plan(candidate: ScheduleSolution, report: VerificationReport) -> tuple[EpochPlan, PatternTransition]:
                nonlocal transition_ms
                started = perf_counter()
                bridge = plan_pattern_transition(old_sc, old, sc, candidate, guard_alignment_slots=sc.num_slots)
                transition_ms += 1000 * (perf_counter() - started)
                return EpochPlan(
                    sc, cycles, candidate, report, bridge.first_new, bridge.idle_slots,
                    modified_boundary=bridge.first_new is not candidate or bridge.last_old is not old,
                ), bridge

            if method in ("cold_service", "min_service"):
                assert min_beam_service_ratio is not None
                hard_sc = replace(sc, config=replace(sc.config, fairness_weight=0))
                reserve = min(1.0, min_beam_service_ratio * cycles / max(1, cycles - 3))
                candidates = [("cold", solve_min_service_greedy(hard_sc, reserve, seed=42 + index))]
                if prev and method == "min_service":
                    candidates.insert(0, ("warm", warm_start_repair(hard_sc, old, seed=42 + index,
                                                                    previous_scenario=old_sc)))
                choices, scores = [], []

                def consider(source: str, candidate: ScheduleSolution) -> None:
                    report = verify_schedule(hard_sc, candidate)
                    if not report.feasible:
                        raise RuntimeError(f"{method}, epoch {index}: {report.violations}")
                    plan, candidate_bridge = make_plan(candidate, report)
                    plan.service_source = source
                    choices.append((plan, candidate_bridge))
                    scores.append(score_candidate(plan, candidate_bridge, prev, per_beam=True))

                for source, candidate in candidates:
                    consider(source, candidate)
                winner, admitted = pick_service_candidate(scores, 100 * min_beam_service_ratio)
                if service_bounds[index] + 1e-7 >= min_beam_service_ratio:
                    for retry in range(1, 5):
                        if admitted:
                            break
                        consider("cold_retry", solve_min_service_greedy(hard_sc, reserve, seed=42 + index + 1000 * retry))
                        winner, admitted = pick_service_candidate(scores, 100 * min_beam_service_ratio)
                current, bridge = choices[winner]
                current.service_admitted = admitted
                current.projected_min_pct = scores[winner][1]
            else:
                if method == "greedy":
                    sol = solve_naive_greedy(sc, seed=42 + index)
                else:
                    sol = (warm_start_repair(sc, old, seed=42 + index, previous_scenario=old_sc)
                           if prev else solve_hybrid(sc, neighborhood_time_s=0, seed=42 + index))
                    if not focus and milp_stride and (index % milp_stride == 0 or begin + end == 0 or index == len(edges) - 2):
                        attempt = True
                        refined = reoptimize_neighborhood(sc, sol, milp_time_s)
                        improved = not refined.status.startswith("Kept verified initial solution.")
                        sol = refined
                report = verify_schedule(sc, sol)
                if not report.feasible:
                    raise RuntimeError(f"{method}, epoch {index}: {report.violations}")
                current, bridge = make_plan(sol, report)
            if focus:
                assert zenith_policy is not None and prev is not None
                warm_score = score_candidate(current, bridge, prev)
                low_epochs = low_epochs + 1 if warm_score[1] < zenith_policy.minimum_pct else 0
                trigger = entered_zone or (low_epochs >= 2 and index - last_refresh >= zenith_policy.cooldown_epochs)
                current.fairness_source = "warm"
                current.projected_min_pct = warm_score[1]
                if trigger:
                    last_refresh = index
                    choices = [(current, bridge)]
                    scores = [warm_score]
                    cold = solve_naive_greedy(sc, seed=42 + index)
                    cold_report = verify_schedule(sc, cold)
                    if cold_report.feasible:
                        cold_plan, cold_bridge = make_plan(cold, cold_report)
                        cold_plan.fairness_source = "cold"
                        choices.append((cold_plan, cold_bridge))
                        scores.append(score_candidate(cold_plan, cold_bridge, prev))

                    seed_plan = choices[pick_fair_candidate(scores, zenith_policy.net_retention)][0]
                    attempt = True
                    repaired = solve_fairness_candidate(
                        sc, seed_plan.solution, seed_plan.report, time_limit_s=zenith_policy.repair_limit_s,
                        throughput_retention=zenith_policy.net_retention,
                    )
                    if not repaired.status.startswith("FAILED"):
                        repaired_report = verify_schedule(sc, repaired)
                        if repaired_report.feasible:
                            repaired_plan, repaired_bridge = make_plan(repaired, repaired_report)
                            repaired_plan.fairness_source = "milp"
                            choices.append((repaired_plan, repaired_bridge))
                            scores.append(score_candidate(repaired_plan, repaired_bridge, prev))

                    winner = pick_fair_candidate(scores, zenith_policy.net_retention)
                    current, bridge = choices[winner]
                    current.fairness_trigger = True
                    current.projected_min_pct = scores[winner][1]
                    current.projected_retention_pct = 100 * scores[winner][0] / max(1e-9, max(net for net, _ in scores))
                    improved = current.fairness_source == "milp"
                    if current.projected_min_pct >= zenith_policy.minimum_pct:
                        low_epochs = 0
            current.solve_ms = 1000 * (perf_counter() - t0) - transition_ms
            current.transition_ms = transition_ms
            current.milp_attempted = attempt
            current.milp_improved = improved
            if prev:
                rows.append(record_epoch(prev, bridge.last_old, grid_demand, method, min_beam_service_ratio))
            pending[method] = current
            if method == "proposed":
                proposed_bridge = bridge
        if index % 25 == 0 or begin + end == 0 or index == len(edges) - 2:
            print(f"  epoch {index + 1}/{len(edges) - 1}, t={sc.sat_time_s:+.2f} s, "
                  f"{sc.num_beams} visible beams", flush=True)

    exits = {}
    for method, prev in pending.items():
        bridge = plan_pattern_transition(prev.scenario, prev.solution, outside, empty)
        rows.append(record_epoch(prev, bridge.last_old, grid_demand, method, min_beam_service_ratio))
        exits[method] = int(bridge.last_old is not prev.solution)
    if min_beam_service_ratio is not None:
        for row in rows:
            bound = service_bounds[row["epoch"]]
            row["service_upper_bound_pct"] = 100 * bound
            row["service_floor_impossible"] = int(bound + 1e-7 < min_beam_service_ratio)
            if row["minimum_eligible_beam_pct"] > row["service_upper_bound_pct"] + 1e-5:
                raise RuntimeError("Measured net service exceeds its airtime relaxation bound.")
    return rows, {"edge_s": edge_s, "scheduled_edge_s": edges[-1] * cycle_s, "cfg": cfg,
                  "grid_beams": reference.num_beams, "exit_modified": exits, "methods": methods,
                  "zenith_policy": zenith_policy, "min_beam_service_ratio": min_beam_service_ratio}


def plot_pass(rows: list[dict], info: dict, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.6), sharex=True)
    geometry, goodput, fairness, runtime = axes.flat
    time_grid = np.linspace(-info["edge_s"], info["edge_s"], 1201)
    themes = [("greedy", "Fair slot-greedy", "#526882"), ("proposed", "Warm repair + periodic MILP", "#087f73")]
    policy = info["zenith_policy"]
    service_floor = info["min_beam_service_ratio"]
    zone = [r["mid_s"] for r in rows if r["fairness_source"]]
    if policy:
        themes.append(("fair_zenith", "Zenith fairness repair", "#b34826"))
    if service_floor is not None:
        themes.append(("min_service", "Per-beam service floor", "#b34826"))
    if "cold_service" in info["methods"]:
        themes = [("cold_service", "Quota greedy", "#526882"),
                  ("min_service", "Quota greedy + warm repair", "#b34826")]
    if "reuse_service" in info["methods"]:
        themes.append(("reuse_service", "Interleaved slots + control reuse", "#65499a"))
    if "candidate_optimal" in info["methods"]:
        themes.append(("candidate_optimal", "Optimal candidate path (offline)", "#087f73"))
    if "budget_service" in info["methods"]:
        themes = [("budget_service", "Dynamic barrier (no exchange)", "#526882"),
                  ("local_service", "Final budgeted exchange", "#b34826")]
    geometry.plot(time_grid, center_elevation(time_grid, info["cfg"]), color="#233571", linewidth=2,
                  label="Grid-center elevation")
    geometry.set_ylabel("Elevation (°)")
    geometry.set_ylim(28, 95)
    geometry.set_yticks([30, 45, 60, 75, 90])
    geometry.set_title("Overhead geometry and usable grid")
    reference = [r for r in rows if r["method"] == info["methods"][0]]
    geometry.plot([r["mid_s"] for r in reference], [r["min_beam_elevation_deg"] for r in reference],
                  color="#ad5718", linewidth=1.5, linestyle="--", label="Worst beam elevation")
    vis = geometry.twinx()
    vis.step([r["mid_s"] for r in reference], [r["visible_beams"] for r in reference], where="mid",
             color="#6b7f99", linewidth=1.2, linestyle=":", label="Visible beam positions")
    vis.set_ylabel("Visible beam positions", color="#6b7f99")
    vis.set_ylim(0, info["grid_beams"] + 1)
    vis.set_yticks([0, 80, 160, 240, 313] if info["grid_beams"] == 313 else [0, 5, 10, 15, info["grid_beams"]])
    h1, l1 = geometry.get_legend_handles_labels()
    h2, l2 = vis.get_legend_handles_labels()
    geometry.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.5, framealpha=0.92)
    for method, label, color in themes:
        data = [r for r in rows if r["method"] == method]
        time = [r["mid_s"] for r in data]
        line_style = "--" if method == "candidate_optimal" else "-"
        goodput.plot(time, [r["net_mbps"] for r in data], color=color, label=label,
                     linestyle=line_style, linewidth=1.2 if method == "candidate_optimal" else 1.6)
        metric = "minimum_eligible_beam_pct" if service_floor is not None else "minimum_eligible_stream_pct"
        fairness.plot(time, [r[metric] for r in data], color=color, linestyle=line_style, linewidth=1.4)
        if method != "candidate_optimal":
            runtime.plot(time, [r["solve_ms"] + r["transition_ms"] for r in data], color=color, linewidth=1.0)
        if method == "fair_zenith":
            triggers = [r for r in data if r["fairness_trigger"]]
            fairness.scatter([r["mid_s"] for r in triggers], [r["minimum_eligible_stream_pct"] for r in triggers],
                             color=color, edgecolors="white", linewidths=0.6, s=18, zorder=3)
    if "steady_goodput_upper_bound_mbps" in reference[0]:
        goodput.plot([r["mid_s"] for r in reference], [r["steady_goodput_upper_bound_mbps"] for r in reference],
                     color="#333333", linestyle="--", linewidth=1.2, label="Airtime-relaxation upper bound")
    goodput.set_title("Delivered traffic including transitions")
    goodput.set_ylabel("DL + UL goodput (Mbit/s)")
    goodput.legend(loc="lower center", fontsize=8)
    if service_floor is not None:
        fairness.set_title("Lowest per-beam net service per epoch")
        fairness.axhline(100 * service_floor, color="#666666", linewidth=1, linestyle="--",
                         label=f"Service floor ({100 * service_floor:g}%)")
        fairness.legend(loc="lower center", fontsize=8)
    else:
        fairness.set_title("Lowest eligible DL/UL satisfaction per epoch")
    fairness.set_ylabel("Satisfaction (%)")
    fairness.set_ylim(0, 104)
    runtime.set_title("Scheduling and transition planning")
    runtime.set_ylabel("Elapsed time (ms)")
    runtime.set_yscale("log")
    runtime.axhline(info.get("budget_ms", 1000 * info.get("cadence_s", 1)), color="#a84e34", linewidth=1, linestyle="--")
    for ax in axes.flat:
        if zone:
            ax.axvspan(min(zone) - 0.5, max(zone) + 0.5, color="#dca067", alpha=0.17, linewidth=0)
        ax.axvline(0, color="#a1a9b4", linewidth=0.8, linestyle=":")
        ax.grid(alpha=0.22)
        ax.set_xlim(-info["edge_s"], info["edge_s"])
    for ax in axes[1]:
        ax.set_xlabel("Seconds from grid-center zenith")
    fig.tight_layout()
    fig.savefig(output, dpi=175)
    plt.close(fig)


def print_summary(rows: list[dict], info: dict) -> None:
    duration_s = 2 * info["scheduled_edge_s"]
    print(f"\nScheduled span: {duration_s:.3f} s of {2 * info['edge_s']:.6f} s; "
          f"visible beams {min(r['visible_beams'] for r in rows)}–{info['grid_beams']}")
    for method in info["methods"]:
        data = [r for r in rows if r["method"] == method]
        delivered = sum(r["served_dl_kbits"] + r["served_ul_kbits"] for r in data)
        total_ms = [r["solve_ms"] + r["transition_ms"] for r in data]
        print(f"{method}: {delivered / duration_s / 1000:.2f} Mbit/s, "
              f"eligible satisfaction {100 * delivered / sum(r['offered_eligible_kbits'] for r in data):.2f}%, "
              f"grid satisfaction {100 * delivered / sum(r['offered_grid_kbits'] for r in data):.2f}%, "
              f"minimum-stream median {np.median([r['minimum_eligible_stream_pct'] for r in data]):.2f}%, "
              f"minimum-stream worst {min(r['minimum_eligible_stream_pct'] for r in data):.2f}%")
        print(f"  repaired boundaries {sum(r['entry_modified'] for r in data[1:])}/{len(data)-1}, "
              f"idle {sum(r['entry_idle_slots'] for r in data) * info['cfg'].t_slot_ms:.1f} ms, "
              f"omitted DL/UL {sum(r['omitted_dl_beam_slots'] for r in data)}/{sum(r['omitted_ul_beam_slots'] for r in data)}, "
              f"exit repair {info['exit_modified'][method]}, "
              f"median/p95/max latency {np.median(total_ms):.1f}/{np.percentile(total_ms, 95):.1f}/{max(total_ms):.1f} ms, "
              f"MILP improved {sum(r['milp_improved'] for r in data)}/{sum(r['milp_attempted'] for r in data)}")
        if info["min_beam_service_ratio"] is not None:
            values = [r["minimum_eligible_beam_pct"] for r in data]
            print(f"  per-beam service median/worst {np.median(values):.2f}/{min(values):.2f}%, "
                  f"floor met {sum(r['service_floor_met'] for r in data)}/{len(data)}, "
                  f"beam-epochs below floor {sum(r['beams_below_floor'] for r in data)}")
            if method == "min_service":
                print(f"  admitted {sum(r['service_admitted'] for r in data)}/{len(data)}, "
                      f"warm selected {sum(r['service_source'] == 'warm' for r in data)}, "
                      f"airtime-bound infeasible epochs {sum(r['service_floor_impossible'] for r in data)}")
        if info["zenith_policy"]:
            for elevation in (75, 85):
                high = [r for r in data if r["center_elevation_deg"] >= elevation]
                minimum_pct = [r["minimum_eligible_stream_pct"] for r in high]
                idle_ms = sum(r["entry_idle_slots"] for r in high) * info["cfg"].t_slot_ms
                print(f"  elevation >= {elevation}° ({len(high)} epochs): {np.mean([r['net_mbps'] for r in high]):.2f} Mbit/s, "
                      f"minimum-stream median/worst {np.median(minimum_pct):.2f}/{min(minimum_pct):.2f}%, idle {idle_ms:.0f} ms")
            apex = min(data, key=lambda r: abs(r["mid_s"]))
            print(f"  apex: {apex['net_mbps']:.2f} Mbit/s, minimum stream {apex['minimum_eligible_stream_pct']:.2f}%")
        if method == "fair_zenith":
            refreshes = [r for r in data if r["fairness_trigger"]]
            if refreshes:
                choices = {s: sum(r["fairness_source"] == s for r in refreshes) for s in ("warm", "cold", "milp")}
                print(f"  fairness refreshes {len(refreshes)}, selected {choices}, "
                      f"lowest projected retention {min(r['projected_retention_pct'] for r in refreshes):.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--milp-stride", type=int, default=10, help="epochs between periodic MILP repairs; 0 disables periodic repairs")
    parser.add_argument("--milp-time-s", type=float, default=0.45, help="HiGHS limit for a periodic repair")
    policies = parser.add_mutually_exclusive_group()
    policies.add_argument("--zenith-fairness", action="store_true", help="run the legacy zenith fairness policy")
    policies.add_argument("--min-beam-service", type=float, nargs="?", const=MIN_BEAM_SERVICE_RATIO, metavar="RATIO",
                          help="require this fraction of each beam's net demand (default in this mode: 0.30)")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.milp_stride < 0 or not math.isfinite(args.milp_time_s) or args.milp_time_s <= 0:
        parser.error("MILP stride must be nonnegative and time limit must be finite and positive")
    if args.min_beam_service is not None and not 0 <= args.min_beam_service <= 1:
        parser.error("per-beam service ratio must be in [0, 1]")
    policy = ZenithPolicy() if args.zenith_fairness else None
    rows, info = run_full_pass(args.milp_stride, args.milp_time_s, policy,
                               min_beam_service_ratio=args.min_beam_service)
    print_summary(rows, info)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = "full_pass_min_service" if args.min_beam_service is not None else ("full_pass_fairness" if policy else "full_pass")
    with (args.output_dir / f"{stem}.csv").open("w", encoding="utf-8", newline="") as handle:
        columns = list(rows[0])
        if policy is None and args.min_beam_service is None:
            columns = columns[:columns.index("fairness_trigger")]
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    plot_pass(rows, info, args.output_dir / f"{stem}.png")
    print(f"Saved {len(rows)} observations and the pass plot to {args.output_dir}")


if __name__ == "__main__":
    main()
