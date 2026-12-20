"""
Extended Experiments for LEO Regenerative NTN HD-FDD Beam-Slot Joint Allocation:

  Experiment 3: Large-Scale 37-Beam Benchmark (3 hex rings, T=160 slots)
                comparing Lagrangian Dual Decomposition (Global Dual UB + Primal Recovery),
                CBH-ALNS (Onboard Real-Time), and Naive Slot-Greedy.
  Experiment 4: Parameter Sensitivity Analysis (19-beam cluster):
                - Sweep A: Pattern Refresh Period T_ep in {0.02, 0.5, 1, 3, 5, 10} s
                - Sweep B: PUCCH HARQ-ACK Capacity C_ACK in {1, 2, 4, 8, 16, Unlimited}
                - Sweep C: Active Beam Limit M_DL=M_UL in {2, 3, 4, 5, 6}
  Experiment 5: Fair allocation with greedy/CBH portfolio and restricted MILP.

Saves charts to:
  - results/exp3_largescale_37beam.png
  - results/exp4_sensitivity.png
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from heuristic_solver import solve_cbh_alns, solve_hybrid, solve_naive_greedy
from lagrangian_solver import LagrangianResult, solve_lagrangian
from ntn_geometry import NTNConfig, build_ntn_scenario, summarize_scenario
from verifier import ScheduleSolution, VerificationReport, verify_schedule


def plot_exp3_37beam(
    ld_res: LagrangianResult,
    results: List[Tuple[str, ScheduleSolution, VerificationReport]],
    out_path: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.6))

    # Panel 1: LD convergence curve (Dual UB vs Primal LB)
    iters = np.arange(1, len(ld_res.dual_history) + 1)
    axes[0].plot(iters, np.array(ld_res.dual_history) / 1000.0, "o-", color="#dc2626", linewidth=2, markersize=4, label="Dual Upper Bound (LD)")
    axes[0].plot(iters, np.array(ld_res.primal_history) / 1000.0, "s-", color="#2563eb", linewidth=2, markersize=4, label="LD Primal Recovery")
    # Overlay CBH-ALNS horizontal reference line
    cbh_obj = results[1][2].objective / 1000.0
    axes[0].axhline(cbh_obj, color="#059669", linestyle="--", linewidth=1.8, label=f"CBH-ALNS ({cbh_obj:.2f}k)")
    axes[0].set_xlabel("Subgradient Iteration")
    axes[0].set_ylabel("Weighted Objective (×10³)")
    axes[0].set_title("37-Beam Lagrangian Convergence", fontweight="bold")
    axes[0].legend(fontsize=8.2, loc="best")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # Panel 2: Satisfaction % comparison
    names = [r[0] for r in results]
    dl_sats = [r[2].dl_satisfaction_pct for r in results]
    ul_sats = [r[2].ul_satisfaction_pct for r in results]
    tot_sats = [r[2].total_satisfaction_pct for r in results]

    x = np.arange(len(names))
    w = 0.25
    axes[1].bar(x - w, dl_sats, width=w, label="DL Sat (%)", color="#2563eb")
    axes[1].bar(x, ul_sats, width=w, label="UL Sat (%)", color="#dc2626")
    axes[1].bar(x + w, tot_sats, width=w, label="Total Sat (%)", color="#0f766e")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, fontsize=8.5)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Demand Satisfaction (%)")
    axes[1].set_title("37-Beam Throughput Satisfaction", fontweight="bold")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for i, val in enumerate(tot_sats):
        axes[1].text(i + w, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel 3: Runtime (ms, log scale) + Proven Gap to LD Dual UB
    times_ms = [max(0.1, r[1].solve_time_s * 1000.0) for r in results]
    colors = ["#7c3aed", "#059669", "#f59e0b"]
    bars = axes[2].bar(x, times_ms, width=0.48, color=colors)
    axes[2].set_yscale("log")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, fontsize=8.5)
    axes[2].set_ylabel("Solve Time (ms, log scale)")
    axes[2].set_title("37-Beam Latency & Gap to Global UB", fontweight="bold")
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, tms, (_, _, rep) in zip(bars, times_ms, results):
        gap = 100.0 * (ld_res.best_dual_ub - rep.objective) / max(1e-9, ld_res.best_dual_ub)
        axes[2].text(
            bar.get_x() + bar.get_width() / 2, tms * 1.18,
            f"{tms:.0f} ms\n(Gap {gap:.1f}%)", ha="center", va="bottom", fontsize=8,
        )
    axes[2].set_ylim(10, max(times_ms) * 4.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_exp4_sensitivity(
    tep_data: List[Dict[str, float]],
    cack_data: List[Dict[str, float]],
    mbeam_data: List[Dict[str, float]],
    out_path: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7))

    # Panel A: T_ep sensitivity
    teps = [d["t_ep"] for d in tep_data]
    sat_cbh = [d["cbh_sat"] for d in tep_data]
    sat_grd = [d["grd_sat"] for d in tep_data]
    gb_w = [d["avg_gb"] for d in tep_data]

    ax1 = axes[0]
    l1 = ax1.plot(teps, sat_cbh, "o-", color="#059669", linewidth=2, label="CBH-ALNS Sat (%)")
    l2 = ax1.plot(teps, sat_grd, "s--", color="#f59e0b", linewidth=1.8, label="Naive Greedy Sat (%)")
    ax1.axvline(1.0, color="#64748b", linestyle=":", linewidth=1.4, label="Recommended T_ep=1s")
    ax1.set_xlabel("Pattern Refresh Period T_ep (s)")
    ax1.set_ylabel("Total Satisfaction (%)")
    ax1.set_ylim(max(0, min(sat_grd) - 6), 102)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax1b = ax1.twinx()
    l3 = ax1b.plot(teps, gb_w, "^:", color="#dc2626", linewidth=1.8, label="Avg Guard Band (slots)")
    ax1b.set_ylabel("Avg Guard Band Width (slots)", color="#dc2626")
    ax1b.set_ylim(3.5, max(gb_w) + 1.5)

    lines = l1 + l2 + l3
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=7.8, framealpha=0.92)
    ax1.set_title("(a) Refresh Period T_ep Sensitivity", fontweight="bold")

    # Panel B: C_ACK sensitivity
    cack_labels = [d["label"] for d in cack_data]
    x_c = np.arange(len(cack_labels))
    cack_sat = [d["cbh_sat"] for d in cack_data]
    cack_pure_ul = [d["pure_ul"] for d in cack_data]

    ax2 = axes[1]
    l4 = ax2.plot(x_c, cack_sat, "o-", color="#2563eb", linewidth=2, label="CBH-ALNS Sat (%)")
    ax2.set_xticks(x_c)
    ax2.set_xticklabels(cack_labels, fontsize=8.5)
    ax2.set_xlabel("PUCCH HARQ-ACK Capacity C_ACK")
    ax2.set_ylabel("Total Satisfaction (%)", color="#2563eb")
    ax2.set_ylim(max(0, min(cack_sat) - 8), 102)
    ax2.grid(True, linestyle="--", alpha=0.4)

    ax2b = ax2.twinx()
    l5 = ax2b.bar(x_c, cack_pure_ul, width=0.42, alpha=0.28, color="#06b6d4", label="Pure PUCCH UL Slots")
    ax2b.set_ylabel("Pure PUCCH Control Slots", color="#0891b2")
    ax2b.set_ylim(0, max(max(cack_pure_ul) * 1.35, 10))

    ax2.legend([l4[0], l5], ["CBH-ALNS Sat (%)", "Pure PUCCH UL Slots"], loc="lower right", fontsize=8, framealpha=0.92)
    ax2.set_title("(b) PUCCH Capacity C_ACK Sensitivity", fontweight="bold")

    # Panel C: Active beam budget M_DL = M_UL sensitivity
    ms = [d["m_beam"] for d in mbeam_data]
    m_cbh = [d["cbh_sat"] for d in mbeam_data]
    m_grd = [d["grd_sat"] for d in mbeam_data]
    m_pure_cbh = [d["cbh_pure"] for d in mbeam_data]
    m_pure_grd = [d["grd_pure"] for d in mbeam_data]

    ax3 = axes[2]
    ax3.plot(ms, m_cbh, "o-", color="#059669", linewidth=2.2, label="CBH-ALNS Sat (%)")
    ax3.plot(ms, m_grd, "s--", color="#f59e0b", linewidth=2.0, label="Naive Greedy Sat (%)")
    ax3.fill_between(ms, m_grd, m_cbh, color="#10b981", alpha=0.14, label="Burst-Coupling Gain")
    ax3.set_xticks(ms)
    ax3.set_xlabel("Max Active Beams per Slot (M_DL = M_UL)")
    ax3.set_ylabel("Total Satisfaction (%)")
    ax3.set_ylim(max(0, min(m_grd) - 8), 105)
    ax3.grid(True, linestyle="--", alpha=0.4)
    ax3.legend(loc="lower right", fontsize=8.2, framealpha=0.92)
    ax3.set_title("(c) Active Beam Budget M Sensitivity", fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.makedirs("results", exist_ok=True)

    # =========================================================================
    # EXPERIMENT 3: Large-Scale 37-Beam Benchmark (Lagrangian vs CBH vs Greedy)
    # =========================================================================
    print("=" * 78)
    print("EXPERIMENT 3: Large-Scale 37-Beam Benchmark (3 Hex Rings, T=160)")
    print("=" * 78)
    cfg37 = NTNConfig(
        num_rings_hex=3,       # 37 beams
        cycle_slots=160,       # 20 ms
        m_dl=6,
        m_ul=6,
        gamma_min_deg=6.0,
        c_ack=8,
        epoch_duration_s=1.0,
    )
    sc37 = build_ntn_scenario(cfg37, sat_time_s=-35.0, pass_offset_y_km=160.0, seed=101)
    print(summarize_scenario(sc37))

    ld37 = solve_lagrangian(sc37, max_iters=22, primal_every=4, max_workers=8, seed=101)
    rep37_ld = verify_schedule(sc37, ld37.best_solution)
    assert rep37_ld.feasible, f"LD Primal failed: {rep37_ld.violations}"

    sol37_cbh = solve_cbh_alns(sc37, alns_budget_ms=180.0, seed=101)
    rep37_cbh = verify_schedule(sc37, sol37_cbh)
    assert rep37_cbh.feasible, f"CBH-ALNS failed: {rep37_cbh.violations}"

    sol37_grd = solve_naive_greedy(sc37, seed=101)
    rep37_grd = verify_schedule(sc37, sol37_grd)
    assert rep37_grd.feasible, f"Naive Greedy failed: {rep37_grd.violations}"

    exp3_results = [
        ("Lagrangian\nDual Decomp", ld37.best_solution, rep37_ld),
        ("CBH-ALNS", sol37_cbh, rep37_cbh),
        ("Naive\nGreedy", sol37_grd, rep37_grd),
    ]
    print(f"  -> Proven Global Dual Upper Bound (LD): {ld37.best_dual_ub:,.2f}")
    print(f"  -> ALNS iterations: {sol37_cbh.alns_iterations}")
    for _, sol, rep in exp3_results:
        gap = 100.0 * (ld37.best_dual_ub - rep.objective) / max(1e-9, ld37.best_dual_ub)
        print(f"  {rep.summary(sol.name, sol.solve_time_s)} | Gap-to-UB={gap:.2f}%")

    exp3_path = os.path.join("results", "exp3_largescale_37beam.png")
    plot_exp3_37beam(ld37, exp3_results, exp3_path)
    print(f"  -> Saved 37-beam benchmark plot: {exp3_path}")

    # =========================================================================
    # EXPERIMENT 4: Parameter Sensitivity Analysis (19-Beam Regional Cluster)
    # =========================================================================
    print("\n" + "=" * 78)
    print("EXPERIMENT 4: Parameter Sensitivity Analysis (19-Beam Cluster)")
    print("=" * 78)

    # Fixed reference demands so parameter sweeps isolate pure physical/protocol effects
    base_cfg = NTNConfig(
        num_rings_hex=2,       # 19 beams
        cycle_slots=160,
        m_dl=4,
        m_ul=4,
        gamma_min_deg=6.5,
        c_ack=8,
        epoch_duration_s=1.0,
    )
    base_sc = build_ntn_scenario(base_cfg, sat_time_s=-38.0, pass_offset_y_km=160.0, seed=42)
    fixed_dem = (
        np.array([b.demand_dl_kbits for b in base_sc.beams]),
        np.array([b.demand_ul_kbits for b in base_sc.beams]),
    )

    # --- Sweep A: Pattern Refresh Period T_ep ---
    print("\n[Sweep A] Pattern Refresh Period T_ep (s):")
    tep_data: List[Dict[str, float]] = []
    for tep in [0.02, 0.5, 1.0, 3.0, 5.0, 10.0]:
        cfg_a = NTNConfig(
            num_rings_hex=2, cycle_slots=160, m_dl=4, m_ul=4,
            gamma_min_deg=6.5, c_ack=8, epoch_duration_s=tep,
        )
        sc_a = build_ntn_scenario(cfg_a, sat_time_s=-38.0, pass_offset_y_km=160.0, seed=42, custom_demands=fixed_dem)
        sol_c = solve_cbh_alns(sc_a, alns_budget_ms=90.0, seed=42)
        rep_c = verify_schedule(sc_a, sol_c)
        assert rep_c.feasible, f"Sweep A CBH failed at T_ep={tep}: {rep_c.violations}"
        sol_g = solve_naive_greedy(sc_a, seed=42)
        rep_g = verify_schedule(sc_a, sol_g)
        assert rep_g.feasible, f"Sweep A Greedy failed at T_ep={tep}: {rep_g.violations}"
        avg_gb = float(np.mean([len(b.guard_band) for b in sc_a.beams]))
        print(
            f"  T_ep={tep:5.2f}s | AvgGB={avg_gb:.2f} slots | IntEdges={len(sc_a.interference_edges):2d} | "
            f"CBH-ALNS={rep_c.total_satisfaction_pct:5.2f}% | Greedy={rep_g.total_satisfaction_pct:5.2f}%"
        )
        tep_data.append({
            "t_ep": tep, "avg_gb": avg_gb,
            "cbh_sat": rep_c.total_satisfaction_pct, "grd_sat": rep_g.total_satisfaction_pct,
        })

    # --- Sweep B: PUCCH HARQ-ACK Capacity C_ACK ---
    print("\n[Sweep B] PUCCH HARQ-ACK Capacity C_ACK:")
    cack_data: List[Dict[str, float]] = []
    for c_ack_val, label in [(1, "1"), (2, "2"), (4, "4"), (8, "8"), (16, "16"), (None, "Inf")]:
        cfg_b = NTNConfig(
            num_rings_hex=2, cycle_slots=160, m_dl=4, m_ul=4,
            gamma_min_deg=6.5, c_ack=c_ack_val, epoch_duration_s=1.0,
        )
        sc_b = build_ntn_scenario(cfg_b, sat_time_s=-38.0, pass_offset_y_km=160.0, seed=42, custom_demands=fixed_dem)
        sol_c = solve_cbh_alns(sc_b, alns_budget_ms=90.0, seed=42)
        rep_c = verify_schedule(sc_b, sol_c)
        assert rep_c.feasible, f"Sweep B failed at C_ACK={label}: {rep_c.violations}"
        print(
            f"  C_ACK={label:>3s} | TotalSat={rep_c.total_satisfaction_pct:5.2f}% "
            f"(DL={rep_c.dl_satisfaction_pct:5.2f}%, UL={rep_c.ul_satisfaction_pct:5.2f}%) | "
            f"PurePUCCH={rep_c.pure_ctrl_ul_slots:3d} slots"
        )
        cack_data.append({
            "label": label, "cbh_sat": rep_c.total_satisfaction_pct,
            "dl_sat": rep_c.dl_satisfaction_pct, "pure_ul": rep_c.pure_ctrl_ul_slots,
        })

    # --- Sweep C: Active Beam Budget M_DL = M_UL ---
    print("\n[Sweep C] Active Beam Budget M_DL = M_UL:")
    mbeam_data: List[Dict[str, float]] = []
    for m_val in [2, 3, 4, 5, 6]:
        cfg_m = NTNConfig(
            num_rings_hex=2, cycle_slots=160, m_dl=m_val, m_ul=m_val,
            gamma_min_deg=6.5, c_ack=8, epoch_duration_s=1.0,
        )
        sc_m = build_ntn_scenario(cfg_m, sat_time_s=-38.0, pass_offset_y_km=160.0, seed=42, custom_demands=fixed_dem)
        sol_c = solve_cbh_alns(sc_m, alns_budget_ms=90.0, seed=42)
        rep_c = verify_schedule(sc_m, sol_c)
        assert rep_c.feasible, f"Sweep C CBH failed at M={m_val}: {rep_c.violations}"
        sol_g = solve_naive_greedy(sc_m, seed=42)
        rep_g = verify_schedule(sc_m, sol_g)
        assert rep_g.feasible, f"Sweep C Greedy failed at M={m_val}: {rep_g.violations}"
        print(
            f"  M={m_val} | CBH-ALNS={rep_c.total_satisfaction_pct:5.2f}% (PureCtrl={rep_c.pure_ctrl_dl_slots+rep_c.pure_ctrl_ul_slots:2d}) | "
            f"Greedy={rep_g.total_satisfaction_pct:5.2f}% (PureCtrl={rep_g.pure_ctrl_dl_slots+rep_g.pure_ctrl_ul_slots:2d}) | "
            f"Gain={rep_c.total_satisfaction_pct - rep_g.total_satisfaction_pct:+.2f}%"
        )
        mbeam_data.append({
            "m_beam": m_val, "cbh_sat": rep_c.total_satisfaction_pct, "grd_sat": rep_g.total_satisfaction_pct,
            "cbh_pure": rep_c.pure_ctrl_dl_slots + rep_c.pure_ctrl_ul_slots,
            "grd_pure": rep_g.pure_ctrl_dl_slots + rep_g.pure_ctrl_ul_slots,
        })

    exp4_path = os.path.join("results", "exp4_sensitivity.png")
    plot_exp4_sensitivity(tep_data, cack_data, mbeam_data, exp4_path)
    print(f"\n  -> Saved sensitivity curves plot: {exp4_path}")

    print("\nEXPERIMENT 5: Fair CBH and restricted MILP")
    for sc, seed in ((base_sc, 42), (sc37, 101)):
        print(f"  {sc.num_beams} beams, with C8/C9 and fairness enabled")
        cases = (
            ("Fair marginal greedy", lambda: solve_naive_greedy(sc, seed=seed)),
            ("CBH without progressive seed", lambda: solve_cbh_alns(sc, alns_budget_ms=0, seed=seed, fair_seed=False)),
            ("CBH with progressive seed", lambda: solve_cbh_alns(sc, alns_budget_ms=0, seed=seed)),
            ("Progressive CBH + LNS", lambda: solve_cbh_alns(sc, alns_budget_ms=2000, seed=seed)),
            ("Greedy/CBH portfolio + restricted MILP", lambda: solve_hybrid(sc, neighborhood_time_s=2.0, seed=seed)),
        )
        for label, solve in cases:
            sol = solve()
            report = verify_schedule(sc, sol)
            if not report.feasible:
                raise RuntimeError(f"{sol.name} violated constraints: {report.violations}")
            print(f"  {report.summary(label, sol.solve_time_s)} | search iterations={sol.alns_iterations} | {sol.status}")
    print("\nALL EXTENDED EXPERIMENTS & STRICT CONSTRAINT VERIFICATIONS PASSED!")


if __name__ == "__main__":
    main()
