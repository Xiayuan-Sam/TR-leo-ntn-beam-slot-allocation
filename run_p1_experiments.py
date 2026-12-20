"""P1 experiments: multi-seed statistics, transition optimization benchmark and robustness.

Outputs:
  results/multiseed_313.csv
  results/multiseed_summary.csv
  results/transition_optimization.csv
  results/robustness_313.csv
  results/robustness_summary.csv
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from ntn_geometry import NTNConfig, build_ntn_scenario
from run_full_pass_experiment import MIN_BEAM_SERVICE_RATIO, traffic_inputs
from run_sensitivity_experiments import (BASE_RATIO, build_313_base, build_313_scenario,
                                         evaluate_solution, solve_dynamic_barrier, steady_methods, write_csv)
from schedule_transition import (PatternTransition, _measure_boundary, _prepare_boundary,
                                 drain_outgoing_pdsch, measure_pattern_transition,
                                 plan_pattern_transition)
from verifier import verify_schedule


BASE_CFG = NTNConfig(num_rings_hex=10, m_dl=64, m_ul=64, gamma_min_deg=6.5, fairness_weight=0)
REP_EPOCHS = ((-75.0, 100), (-1.0, 100), (75.0, 100))


def grid_for_seed(seed: int):
    return build_313_base(BASE_CFG, seed=seed)


def run_multiseed(output_dir: Path, seeds, alns_ms: float = 250.0, budget_ms: float = 1000.0):
    rows = []
    for demand_seed in seeds:
        ids, grid = grid_for_seed(demand_seed)
        for epoch_idx, (start_s, cycles) in enumerate(REP_EPOCHS):
            start = perf_counter()
            sc = build_313_scenario(BASE_CFG, ids, grid, start_s, cycles, epoch_idx, 0.50)
            geometry_ms = 1000 * (perf_counter() - start)
            reserve = min(1.0, BASE_RATIO * cycles / max(1, cycles - 3))
            for method, sol, elapsed, meta in steady_methods(sc, cycles, epoch_idx, reserve, geometry_ms,
                                                             budget_ms, alns_ms, include_plain=False,
                                                             include_control=False):
                rows.append(evaluate_solution(sc, sol, cycles, method, "multiseed", "demand_seed",
                                              demand_seed, epoch_idx, elapsed, {"demand_seed": demand_seed, **meta}))
            print(f"multiseed {demand_seed} epoch {epoch_idx} done", flush=True)
    write_csv(output_dir / "multiseed_313.csv", rows)
    summary = []
    for method in sorted(set(r["method"] for r in rows)):
        subset = [r for r in rows if r["method"] == method]
        nets = [float(r["net_mbps"]) for r in subset]
        mins = [float(r["minimum_eligible_beam_pct"]) for r in subset]
        summary.append({
            "method": method, "runs": len(subset),
            "admitted_rate": float(np.mean([r["admitted"] for r in subset])),
            "mean_net_mbps": float(np.mean(nets)), "std_net_mbps": float(np.std(nets, ddof=1)) if len(nets) > 1 else 0.0,
            "mean_min_beam_pct": float(np.mean(mins)), "std_min_beam_pct": float(np.std(mins, ddof=1)) if len(mins) > 1 else 0.0,
            "min_min_beam_pct": float(np.min(mins)),
        })
    write_csv(output_dir / "multiseed_summary.csv", summary)
    return rows, summary


def _minimal_silence_and_restore(old_sc, old_sol, new_sc, new_sol):
    """Search minimum silence for conservative boundary data, then greedily restore data."""
    old_rep = verify_schedule(old_sc, old_sol)
    new_rep = verify_schedule(new_sc, new_sol)
    links, old_ack, new_ack = _prepare_boundary(old_sc, old_sol, new_sc, new_sol)
    # conservative baseline: drain crossing old PDSCH and new PUSCH lacking same-cycle DCI
    old_drained = drain_outgoing_pdsch(old_sol, old_ack)
    new_data = new_sol.u_pusch.copy()
    for b in range(new_sc.num_beams):
        for s in np.flatnonzero(new_data[b]):
            if not any(t < s and new_sol.x_dl[b, t] for t in new_sc.w_dci[int(s)]):
                new_data[b, s] = 0
    new_boundary = replace(new_sol, u_pusch=new_data)
    min_idle = max((max(abs(g.start), abs(g.stop - 1)) for _, _, g in links if g), default=0)
    # Search from L=0 upward for the smallest feasible silence under conservative data retention.
    best_idle = min_idle
    for L in range(0, min_idle + 1):
        trial = PatternTransition(old_drained, new_boundary, L)
        if _measure_boundary(new_sc, trial, links, old_ack, new_ack).feasible:
            best_idle = L
            break
    boundary = PatternTransition(old_drained, new_boundary, best_idle)
    # Greedily restore old PDSCH and new PUSCH at the chosen silence if still feasible.
    restored_old = old_drained.d_pdsch.copy()
    restored_new = new_data.copy()
    boundary = PatternTransition(replace(old_drained, d_pdsch=restored_old),
                                 replace(new_sol, u_pusch=restored_new), best_idle)
    for b in range(old_sc.num_beams):
        for t in np.flatnonzero(old_sol.d_pdsch[b]):
            if restored_old[b, t] == 1:
                continue
            trial_old = restored_old.copy()
            trial_old[b, t] = 1
            trial = PatternTransition(replace(old_drained, d_pdsch=trial_old), boundary.first_new, best_idle)
            if _measure_boundary(new_sc, trial, links, old_ack, new_ack).feasible:
                restored_old = trial_old
    boundary = PatternTransition(replace(old_drained, d_pdsch=restored_old), boundary.first_new, best_idle)
    for b in range(new_sc.num_beams):
        for s in np.flatnonzero(new_sol.u_pusch[b]):
            if restored_new[b, s] == 1:
                continue
            trial_new = restored_new.copy()
            trial_new[b, s] = 1
            trial = PatternTransition(boundary.last_old, replace(new_sol, u_pusch=trial_new), best_idle)
            if _measure_boundary(new_sc, trial, links, old_ack, new_ack).feasible:
                restored_new = trial_new
    boundary = PatternTransition(replace(old_drained, d_pdsch=restored_old),
                                 replace(new_sol, u_pusch=restored_new), best_idle)
    report = _measure_boundary(new_sc, boundary, links, old_ack, new_ack)
    return boundary, report


def run_transition_benchmark(output_dir: Path):
    ids, grid = build_313_base(BASE_CFG, 0.50)
    rows = []
    pairs = [(-75.0, -73.0), (-1.0, 1.0), (75.0, 77.0)]
    reserve = min(1.0, BASE_RATIO * 100 / 97)
    for idx, (old_start, new_start) in enumerate(pairs):
        old_sc = build_313_scenario(BASE_CFG, ids, grid, old_start, 100, 2 * idx, 0.50)
        new_sc = build_313_scenario(BASE_CFG, ids, grid, new_start, 100, 2 * idx + 1, 0.50)
        old_sol, _ = solve_dynamic_barrier(old_sc, reserve, 0, 1000.0, exchange=True)
        new_sol, _ = solve_dynamic_barrier(new_sc, reserve, 1, 1000.0, exchange=True)
        # conservative full-cycle aligned plan (as used by full-pass bridge_between)
        started = perf_counter()
        full_plan = plan_pattern_transition(old_sc, old_sol, new_sc, new_sol,
                                            guard_alignment_slots=new_sc.num_slots)
        full_ms = 1000 * (perf_counter() - started)
        full_rep = measure_pattern_transition(old_sc, old_sol, new_sc, new_sol, full_plan)
        rows.append({"pair": f"{old_start}->{new_start}", "method": "conservative_full_cycle",
                     "idle_slots": full_plan.idle_slots,
                     "omitted_dl": int(old_sol.d_pdsch.sum() - full_plan.last_old.d_pdsch.sum()),
                     "omitted_ul": int(new_sol.u_pusch.sum() - full_plan.first_new.u_pusch.sum()),
                     "feasible": int(full_rep.feasible), "solve_ms": full_ms})
        # fine guard alignment (chronological minimum guard envelope)
        started = perf_counter()
        fine_plan = plan_pattern_transition(old_sc, old_sol, new_sc, new_sol,
                                            guard_alignment_slots=1)
        fine_ms = 1000 * (perf_counter() - started)
        fine_rep = measure_pattern_transition(old_sc, old_sol, new_sc, new_sol, fine_plan)
        rows.append({"pair": f"{old_start}->{new_start}", "method": "fine_guard_1",
                     "idle_slots": fine_plan.idle_slots,
                     "omitted_dl": int(old_sol.d_pdsch.sum() - fine_plan.last_old.d_pdsch.sum()),
                     "omitted_ul": int(new_sol.u_pusch.sum() - fine_plan.first_new.u_pusch.sum()),
                     "feasible": int(fine_rep.feasible), "solve_ms": fine_ms})
        # min silence + greedy restore
        started = perf_counter()
        opt_plan, opt_rep = _minimal_silence_and_restore(old_sc, old_sol, new_sc, new_sol)
        opt_ms = 1000 * (perf_counter() - started)
        rows.append({"pair": f"{old_start}->{new_start}", "method": "min_silence_restore",
                     "idle_slots": opt_plan.idle_slots,
                     "omitted_dl": int(old_sol.d_pdsch.sum() - opt_plan.last_old.d_pdsch.sum()),
                     "omitted_ul": int(new_sol.u_pusch.sum() - opt_plan.first_new.u_pusch.sum()),
                     "feasible": int(opt_rep.feasible), "solve_ms": opt_ms})
        print(f"transition pair {old_start}->{new_start} done", flush=True)
    write_csv(output_dir / "transition_optimization.csv", rows)
    return rows


def perturb_scenario(sc, kind: str, value: float):
    if kind == "guard_margin":
        m = int(value)
        beams = [replace(b, delta_low=b.delta_low - m, delta_high=b.delta_high + m,
                         guard_band=set(range(b.delta_low - m, b.delta_high + m + 1)))
                 for b in sc.beams]
        return replace(sc, beams=beams)
    if kind == "ta_bias":
        k = int(value)
        beams = [replace(b, delta_low=b.delta_low + k, delta_high=b.delta_high + k,
                         guard_band=set(range(b.delta_low + k, b.delta_high + k + 1)))
                 for b in sc.beams]
        return replace(sc, beams=beams)
    if kind == "interference_scale":
        f = float(value)
        return replace(sc, interference_dl=sc.interference_dl * f, interference_ul=sc.interference_ul * f)
    raise ValueError(kind)


def run_robustness(output_dir: Path, budget_ms: float = 1000.0, alns_ms: float = 250.0):
    ids, grid = build_313_base(BASE_CFG, 0.50)
    perturbations = [
        ("guard_margin", -2), ("guard_margin", 0), ("guard_margin", 2), ("guard_margin", 4),
        ("ta_bias", 2), ("interference_scale", 0.9), ("interference_scale", 1.0),
        ("interference_scale", 1.1),
    ]
    rows = []
    mismatch_rows = []
    for epoch_idx, (start_s, cycles) in enumerate(REP_EPOCHS):
        start = perf_counter()
        base_sc = build_313_scenario(BASE_CFG, ids, grid, start_s, cycles, epoch_idx, 0.50)
        reserve = min(1.0, BASE_RATIO * cycles / max(1, cycles - 3))
        base_ms = 1000 * (perf_counter() - start)
        nom_sol, _ = solve_dynamic_barrier(base_sc, reserve, epoch_idx, budget_ms, True, base_ms)
        for kind, value in perturbations:
            start = perf_counter()
            sc = perturb_scenario(base_sc, kind, value)
            geometry_ms = base_ms + 1000 * (perf_counter() - start)
            # Evaluate out-of-sample unmodeled mismatch of the nominal schedule on the perturbed true scenario.
            mis_rep = verify_schedule(sc, nom_sol)
            mismatch_rows.append({
                "epoch": epoch_idx, "start_s": start_s, "beams": sc.num_beams,
                "parameter": kind, "value": value,
                "nominal_feasible_on_perturbed": int(mis_rep.feasible),
                "violation_count": len(mis_rep.violations),
                "first_violation": mis_rep.violations[0] if mis_rep.violations else "",
            })
            for method, sol, elapsed, meta in steady_methods(sc, cycles, epoch_idx, reserve, geometry_ms,
                                                             budget_ms, 0, include_plain=False,
                                                             include_control=False):
                rows.append(evaluate_solution(sc, sol, cycles, method, "robustness", kind, value,
                                              epoch_idx, elapsed, meta))
            print(f"robustness epoch {epoch_idx} {kind}={value} done", flush=True)
    write_csv(output_dir / "robustness_313.csv", rows)
    write_csv(output_dir / "robustness_mismatch.csv", mismatch_rows)
    summary = []
    for method in sorted(set(r["method"] for r in rows)):
        for kind in sorted(set(r["parameter"] for r in rows)):
            for value in sorted(set(r["value"] for r in rows if r["parameter"] == kind), key=float):
                subset = [r for r in rows if r["method"] == method and r["parameter"] == kind and r["value"] == value]
                if not subset:
                    continue
                summary.append({
                    "method": method, "parameter": kind, "value": value,
                    "epochs": len(subset),
                    "admitted_rate": float(np.mean([r["admitted"] for r in subset])),
                    "mean_net_mbps": float(np.mean([float(r["net_mbps"]) for r in subset])),
                    "mean_min_beam_pct": float(np.mean([float(r["minimum_eligible_beam_pct"]) for r in subset])),
                    "min_min_beam_pct": float(np.min([float(r["minimum_eligible_beam_pct"]) for r in subset])),
                })
    write_csv(output_dir / "robustness_summary.csv", summary)
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--budget-ms", type=float, default=1000.0)
    parser.add_argument("--lns-ms", "--alns-ms", type=float, default=250.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 142, 242])
    parser.add_argument("--skip-multiseed", action="store_true")
    parser.add_argument("--skip-transition", action="store_true")
    parser.add_argument("--skip-robustness", action="store_true")
    args = parser.parse_args()
    if not args.skip_multiseed:
        run_multiseed(args.output_dir, args.seeds, args.lns_ms, args.budget_ms)
        print("multiseed done")
    if not args.skip_transition:
        run_transition_benchmark(args.output_dir)
        print("transition done")
    if not args.skip_robustness:
        run_robustness(args.output_dir, args.budget_ms, args.lns_ms)
        print("robustness done")


if __name__ == "__main__":
    main()
