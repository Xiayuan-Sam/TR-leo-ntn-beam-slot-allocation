"""Paired ablations of public-channel placement and cross-pattern verification."""

import argparse
import csv
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from heuristic_solver import reoptimize_neighborhood, solve_hybrid
from ntn_geometry import NTNConfig, build_ntn_scenario
from schedule_transition import measure_pattern_transition, plan_pattern_transition
from verifier import verify_schedule


def run_ablation(time_limit_s: float) -> list[dict]:
    rows = []
    cfg19 = NTNConfig(num_rings_hex=2, m_dl=4, m_ul=4, gamma_min_deg=6.5)
    cfg37 = NTNConfig(num_rings_hex=3, m_dl=6, m_ul=6, gamma_min_deg=6.0)
    cases = (
        ("19_early", cfg19, -45, -38, 42),
        ("19_late", cfg19, -15, -38, 42),
        ("37_early", cfg37, -35, -35, 101),
    )
    for label, cfg, start, reference_time, case_seed in cases:
        print(f"{label} | epochs {start} through {start + 5} s", flush=True)
        reference = build_ntn_scenario(cfg, sat_time_s=reference_time, pass_offset_y_km=160, seed=case_seed)
        demands = (np.array([b.demand_dl_kbits for b in reference.beams]),
                   np.array([b.demand_ul_kbits for b in reference.beams]))
        for seed in (case_seed, case_seed + 100):
            previous = {}
            for epoch, ts in enumerate(range(start, start + 6)):
                sc = build_ntn_scenario(cfg, sat_time_s=ts, epoch_id=epoch, pass_offset_y_km=160,
                                        seed=case_seed, custom_demands=demands)
                initial = solve_hybrid(sc, neighborhood_time_s=0, seed=seed + epoch)
                # Alternate call order to reduce a systematic timing advantage for either MILP.
                variants = [("fixed", True), ("joint", False)]
                if epoch % 2:
                    variants.reverse()
                for method, freeze in variants:
                    sol = reoptimize_neighborhood(sc, initial, time_limit_s, freeze_common_slots=freeze, mip_rel_gap=0)
                    report = verify_schedule(sc, sol)
                    if not report.feasible:
                        raise RuntimeError(f"{label}, seed {seed}, epoch {epoch}: {report.violations}")
                    changed = np.count_nonzero(np.any((sol.c_dl != initial.c_dl) | (sol.c_ul != initial.c_ul), axis=1))
                    if freeze and changed:
                        raise RuntimeError("A frozen public allocation changed.")
                    key = {"case": label, "seed": seed, "time_s": ts, "time_limit_s": time_limit_s}
                    rows.append(dict(key, kind="epoch", method=method, objective=report.objective,
                                     satisfaction_pct=report.total_satisfaction_pct, fairness=report.fairness_index,
                                     min_satisfaction_pct=report.min_satisfaction_pct, common_beams_changed=int(changed),
                                     initial_ms=1000 * initial.solve_time_s, neighborhood_ms=1000 * sol.solve_time_s,
                                     neighborhood_upper_bound=sol.neighborhood_upper_bound, status=sol.status))
                    if method not in previous:
                        previous[method] = (sc, sol)
                        continue
                    old_sc, old_sol = previous[method]
                    direct = measure_pattern_transition(old_sc, old_sol, sc, sol)
                    rows.append(dict(key, kind="transition", method=f"{method}_direct", feasible=int(direct.feasible),
                                     **asdict(direct), idle_slots=0, omitted_dl=0, omitted_ul=0))
                    if method == "joint":
                        t0 = perf_counter()
                        plan = plan_pattern_transition(old_sc, old_sol, sc, sol)
                        planning_ms = 1000 * (perf_counter() - t0)
                        transition = measure_pattern_transition(old_sc, old_sol, sc, sol, plan)
                        if not transition.feasible:
                            raise RuntimeError(f"{label}, seed {seed}, epoch {epoch}: {transition.violations}")
                        rows.append(dict(key, kind="transition", method="joint_verified", feasible=1,
                                         **asdict(transition), idle_slots=plan.idle_slots,
                                         omitted_dl=int(old_sol.d_pdsch.sum() - plan.last_old.d_pdsch.sum()),
                                         omitted_ul=int(sol.u_pusch.sum() - plan.first_new.u_pusch.sum()),
                                         transition_ms=planning_ms))
                    previous[method] = (sc, sol)
            print(f"  seed {seed}: six paired steady-state solves and five paired transitions", flush=True)
    return rows


def print_summary(rows: list[dict]) -> None:
    for case in dict.fromkeys(row["case"] for row in rows):
        print(f"\n{case}")
        for method in ("fixed", "joint"):
            epochs = [row for row in rows if row["case"] == case and row["kind"] == "epoch" and row["method"] == method]
            print(f"  {method}: mean objective {mean(row['objective'] for row in epochs):.2f}, "
                  f"satisfaction {mean(row['satisfaction_pct'] for row in epochs):.2f}%, "
                  f"mean of lowest stream satisfaction {mean(row['min_satisfaction_pct'] for row in epochs):.2f}%, "
                  f"mean search {mean(row['neighborhood_ms'] for row in epochs):.1f} ms, "
                  f"moved common slots in {sum(row['common_beams_changed'] > 0 for row in epochs)}/{len(epochs)} epochs")
        for method in ("fixed_direct", "joint_direct", "joint_verified"):
            events = [row for row in rows if row["case"] == case and row["kind"] == "transition" and row["method"] == method]
            totals = {key: sum(event[key] for event in events) for key in (
                "hd_fdd_pairs", "missing_dci", "missing_ack", "excess_ack", "idle_slots", "omitted_dl", "omitted_ul",
            )}
            print(f"  {method}: {sum(event['feasible'] for event in events)}/{len(events)} feasible; {totals}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time-limit-s", type=float, default=2.0, help="HiGHS time limit per neighborhood solve")
    parser.add_argument("--output", type=Path, default=Path("results/ablation.csv"))
    args = parser.parse_args()
    if args.time_limit_s <= 0:
        parser.error("--time-limit-s must be positive")
    rows = run_ablation(args.time_limit_s)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(col for row in rows for col in row))
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print_summary(rows)
    print(f"\nSaved {len(rows)} observations to {args.output}")


if __name__ == "__main__":
    main()
