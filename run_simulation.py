"""
Main simulation & visualization runner for LEO Regenerative NTN HD-FDD
Beam-Slot Joint Allocation.

Runs:
  Experiment 1: 7-beam (tight exact benchmark) & 19-beam (full regional cluster)
                comparing Exact MILP (HiGHS), CBH-ALNS (Onboard), and Naive Greedy.
  Experiment 2: Multi-Epoch LEO orbital pass (t = -45s to 0s) demonstrating
                elevation/guard-band/interference drift and Stage-4 Warm-Start Repair.

Generates plots in ./results/:
  - results/schedule_gantt.png
  - results/algorithm_comparison.png
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from heuristic_solver import solve_cbh_alns, solve_naive_greedy, warm_start_repair
from milp_solver import solve_milp
from ntn_geometry import NTNConfig, NTNScenario, build_ntn_scenario, summarize_scenario
from schedule_transition import plan_pattern_transition
from verifier import ScheduleSolution, VerificationReport, verify_schedule


def plot_schedule_gantt(sc: NTNScenario, sol: ScheduleSolution, out_path: str) -> None:
    """
    Visualize DL and UL beam-slot allocation + highlight HD-FDD guard-band
    projection for beam 0 to verify zero collision visually.
    """
    B, T = sc.num_beams, sc.num_slots
    fig, axes = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True, gridspec_kw={"hspace": 0.25})

    # Color codes: 0=idle(white), 1=unicast data, 2=common(SSB/PRACH), 3=pure ctrl(DCI/PUCCH), 4=HD-FDD guard
    dl_grid = np.zeros((B, T), dtype=int)
    ul_grid = np.zeros((B, T), dtype=int)

    for b in range(B):
        # Mark guard-band zones projected from DL onto UL (light gray shading)
        gb = sc.beams[b].guard_band
        for t in np.flatnonzero(sol.x_dl[b]):
            for d in gb:
                s = (int(t) + d) % T if sc.config.cyclic else int(t) + d
                if 0 <= s < T and sol.x_ul[b, s] == 0:
                    ul_grid[b, s] = 4

        for t in range(T):
            if sol.c_dl[b, t]:
                dl_grid[b, t] = 2
            elif sol.d_pdsch[b, t]:
                dl_grid[b, t] = 1
            elif sol.x_dl[b, t]:
                dl_grid[b, t] = 3

            if sol.c_ul[b, t]:
                ul_grid[b, t] = 2
            elif sol.u_pusch[b, t]:
                ul_grid[b, t] = 1
            elif sol.x_ul[b, t]:
                ul_grid[b, t] = 3

    from matplotlib.colors import ListedColormap
    cmap_dl = ListedColormap(["#f8fafc", "#2563eb", "#f59e0b", "#10b981", "#e2e8f0"])
    cmap_ul = ListedColormap(["#f8fafc", "#dc2626", "#9333ea", "#06b6d4", "#e2e8f0"])

    axes[0].imshow(dl_grid, aspect="auto", interpolation="nearest", cmap=cmap_dl, vmin=0, vmax=4)
    axes[0].set_ylabel("Beam ID (Elev)")
    axes[0].set_title(
        f"Downlink Beam-Slot Schedule ({sol.name}) — B={B}, T={T} slots ({T*sc.config.t_slot_ms:.0f} ms), "
        f"K_offset={sc.k_offset_slots} slots",
        fontsize=11, fontweight="bold",
    )
    axes[0].set_yticks(range(B))
    axes[0].set_yticklabels([f"B{b} ({sc.beams[b].elev_deg:.0f}°)" for b in range(B)], fontsize=7.5)

    dl_patches = [
        mpatches.Patch(color="#2563eb", label="PDSCH (Unicast)"),
        mpatches.Patch(color="#f59e0b", label="SSB / SIB (Common)"),
        mpatches.Patch(color="#10b981", label="Pure DCI (Ctrl)"),
    ]
    axes[0].legend(handles=dl_patches, loc="upper right", ncol=3, fontsize=8.5, framealpha=0.92)

    axes[1].imshow(ul_grid, aspect="auto", interpolation="nearest", cmap=cmap_ul, vmin=0, vmax=4)
    axes[1].set_ylabel("Beam ID (Guard)")
    axes[1].set_xlabel(f"Satellite Slot Index (1 slot = {sc.config.t_slot_ms} ms @ {sc.config.scs_khz} kHz)")
    axes[1].set_title("Uplink Beam-Slot Schedule & Projected HD-FDD Guard-Band Exclusion Zones", fontsize=11, fontweight="bold")
    axes[1].set_yticks(range(B))
    axes[1].set_yticklabels([f"B{b} [{sc.beams[b].delta_low},{sc.beams[b].delta_high}]" for b in range(B)], fontsize=7.5)

    ul_patches = [
        mpatches.Patch(color="#dc2626", label="PUSCH (Unicast)"),
        mpatches.Patch(color="#9333ea", label="PRACH (Common)"),
        mpatches.Patch(color="#06b6d4", label="Pure PUCCH (HARQ-ACK)"),
        mpatches.Patch(color="#e2e8f0", label="HD-FDD Guard Band (Forbidden)"),
    ]
    axes[1].legend(handles=ul_patches, loc="upper right", ncol=4, fontsize=8.5, framealpha=0.92)

    fig.subplots_adjust(left=0.10, right=0.98, top=0.93, bottom=0.08, hspace=0.28)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(
    exp1_results: List[Tuple[str, ScheduleSolution, VerificationReport]],
    epoch_stats: List[Dict[str, float]],
    out_path: str,
) -> None:
    """Plot Algorithm Comparison (Exp 1) and Multi-Epoch Orbital Pass Dynamics (Exp 2)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel 1: Demand satisfaction (%) comparison
    names = [r[0] for r in exp1_results]
    dl_sats = [r[2].dl_satisfaction_pct for r in exp1_results]
    ul_sats = [r[2].ul_satisfaction_pct for r in exp1_results]
    tot_sats = [r[2].total_satisfaction_pct for r in exp1_results]

    x = np.arange(len(names))
    w = 0.25
    axes[0].bar(x - w, dl_sats, width=w, label="DL Sat (%)", color="#2563eb")
    axes[0].bar(x, ul_sats, width=w, label="UL Sat (%)", color="#dc2626")
    axes[0].bar(x + w, tot_sats, width=w, label="Total Sat (%)", color="#0f766e")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=8.5)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Demand Satisfaction (%)")
    axes[0].set_title("19-Beam Throughput Satisfaction", fontweight="bold")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for i, val in enumerate(tot_sats):
        axes[0].text(i + w, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Panel 2: Solve runtime (ms, log scale)
    times_ms = [max(0.1, r[1].solve_time_s * 1000.0) for r in exp1_results]
    colors = ["#475569", "#059669", "#f59e0b"]
    bars = axes[1].bar(x, times_ms, width=0.48, color=colors[:len(names)])
    axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, fontsize=8.5)
    axes[1].set_ylabel("Solve Time (ms, log scale)")
    axes[1].set_title("19-Beam Computation Latency", fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, tms in zip(bars, times_ms):
        axes[1].text(bar.get_x() + bar.get_width() / 2, tms * 1.18, f"{tms:.1f} ms", ha="center", va="bottom", fontsize=8.5)

    # Panel 3: Multi-Epoch orbital pass (cold vs warm-start satisfaction & guard band width)
    ep_t = [e["time_s"] for e in epoch_stats]
    sat_cold = [e["cold_sat"] for e in epoch_stats]
    sat_warm = [e["warm_sat"] for e in epoch_stats]
    avg_gb = [e["avg_gb_width"] for e in epoch_stats]

    ax3 = axes[2]
    l1 = ax3.plot(ep_t, sat_cold, "o-", color="#2563eb", label="CBH-ALNS (Cold)", linewidth=2)
    l2 = ax3.plot(ep_t, sat_warm, "s--", color="#059669", label="Warm-Start Repair", linewidth=2)
    ax3.set_xlabel("Satellite Pass Time (s)")
    ax3.set_ylabel("Total Satisfaction (%)", color="#1e293b")
    ax3.set_ylim(max(0, min(sat_cold + sat_warm) - 10), 105)
    ax3.grid(True, linestyle="--", alpha=0.4)

    ax3b = ax3.twinx()
    l3 = ax3b.plot(ep_t, avg_gb, "^:", color="#d97706", label="Avg Guard Band (slots)", linewidth=1.8)
    ax3b.set_ylabel("Avg Guard Band Width (slots)", color="#d97706")
    ax3b.set_ylim(2, 9)

    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax3.legend(lines, labels, loc="lower left", fontsize=7.8, framealpha=0.9)
    ax3.set_title("Multi-Epoch Pass Dynamics (19 Beams)", fontweight="bold")

    fig.subplots_adjust(left=0.10, right=0.98, top=0.93, bottom=0.08, hspace=0.28)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def print_milp_comparison(milp_sol: ScheduleSolution, cbh: VerificationReport, greedy: VerificationReport) -> None:
    print(f"  -> MILP status: {milp_sol.status}")
    ub = milp_sol.upper_bound
    if ub is None:
        print("  -> Global dual bound unavailable. Gap omitted.")
        return
    gaps = [(ub - rep.objective) / max(1e-9, abs(ub)) * 100 for rep in (cbh, greedy)]
    print(f"  -> MILP Best Dual Upper Bound: {ub:,.2f}")
    print(f"  -> Gap to Global UB: CBH-ALNS={gaps[0]:.2f}% | Naive Greedy={gaps[1]:.2f}%")


def main() -> None:
    os.makedirs("results", exist_ok=True)

    # ------------------------------------------------------------------
    # Experiment 0: Time-limited 7-beam MILP benchmark
    # ------------------------------------------------------------------
    print("=" * 78)
    print("EXPERIMENT 0: 7-Beam MILP Benchmark (H=600km, R_b=50km, 120kHz)")
    print("=" * 78)
    cfg7 = NTNConfig(
        num_rings_hex=1,       # 7 beams
        cycle_slots=160,       # 20 ms
        m_dl=3,
        m_ul=3,
        gamma_min_deg=7.0,
        c_ack=8,
        epoch_duration_s=1.0,
    )
    sc7 = build_ntn_scenario(cfg7, sat_time_s=-40.0, pass_offset_y_km=160.0, seed=7)
    print(summarize_scenario(sc7))

    sol7_milp = solve_milp(sc7, time_limit_s=15.0, mip_rel_gap=1e-3)
    rep7_milp = verify_schedule(sc7, sol7_milp)
    sol7_cbh = solve_cbh_alns(sc7, alns_budget_ms=60.0, seed=7)
    rep7_cbh = verify_schedule(sc7, sol7_cbh)
    sol7_greedy = solve_naive_greedy(sc7, seed=7)
    rep7_greedy = verify_schedule(sc7, sol7_greedy)

    for sol, rep in [(sol7_milp, rep7_milp), (sol7_cbh, rep7_cbh), (sol7_greedy, rep7_greedy)]:
        if sol is sol7_milp and sol.status.startswith("FAILED"):
            continue
        print(" ", rep.summary(sol.name, sol.solve_time_s))
        if not rep.feasible:
            raise RuntimeError(f"{sol.name} violated constraints: {rep.violations}")
    print(f"  -> ALNS iterations: {sol7_cbh.alns_iterations}")
    print_milp_comparison(sol7_milp, rep7_cbh, rep7_greedy)

    # ------------------------------------------------------------------
    # Experiment 1: 19-Beam Regional Cluster (Main Comparison)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("EXPERIMENT 1: 19-Beam Regional Cluster (H=600km, R_b=50km, 120kHz)")
    print("=" * 78)
    cfg19 = NTNConfig(
        num_rings_hex=2,       # 19 beams (~450 km ground region)
        cycle_slots=160,       # 20 ms
        m_dl=4,
        m_ul=4,
        gamma_min_deg=6.5,     # satellite-view angular separation
        c_ack=8,
        epoch_duration_s=1.0,
    )
    sc19 = build_ntn_scenario(cfg19, sat_time_s=-38.0, pass_offset_y_km=160.0, seed=42)
    print(summarize_scenario(sc19))

    sol19_milp = solve_milp(sc19, time_limit_s=20.0, mip_rel_gap=0.01)
    rep19_milp = verify_schedule(sc19, sol19_milp)
    sol19_cbh = solve_cbh_alns(sc19, alns_budget_ms=100.0, seed=42)
    rep19_cbh = verify_schedule(sc19, sol19_cbh)
    sol19_greedy = solve_naive_greedy(sc19, seed=42)
    rep19_greedy = verify_schedule(sc19, sol19_greedy)

    exp1_results = [
        ("MILP\n(HiGHS)", sol19_milp, rep19_milp),
        ("CBH-ALNS", sol19_cbh, rep19_cbh),
        ("Naive\nGreedy", sol19_greedy, rep19_greedy),
    ]
    if sol19_milp.status.startswith("FAILED"):
        exp1_results.pop(0)
    for _, sol, rep in exp1_results:
        print(" ", rep.summary(sol.name, sol.solve_time_s))
        if not rep.feasible:
            raise RuntimeError(f"{sol.name} violated constraints: {rep.violations}")
    print(f"  -> ALNS iterations: {sol19_cbh.alns_iterations}")
    print_milp_comparison(sol19_milp, rep19_cbh, rep19_greedy)

    # Save Gantt chart of the 19-beam CBH-ALNS schedule
    gantt_path = os.path.join("results", "schedule_gantt.png")
    plot_schedule_gantt(sc19, sol19_cbh, gantt_path)
    print(f"  -> Saved schedule Gantt chart: {gantt_path}")

    # ------------------------------------------------------------------
    # Experiment 2: Multi-Epoch LEO Orbital Pass (Warm-Start Repair)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("EXPERIMENT 2: Multi-Epoch LEO Orbital Pass (1 s epochs, report every 9 s)")
    print("=" * 78)
    # Keep fixed demands across epochs so we see pure orbital-geometry effects
    fixed_dem_dl = np.array([b.demand_dl_kbits for b in sc19.beams])
    fixed_dem_ul = np.array([b.demand_ul_kbits for b in sc19.beams])

    epoch_stats: List[Dict[str, float]] = []
    prev_sol: ScheduleSolution | None = None
    prev_sc: NTNScenario | None = None
    direct_switches = bridge_switches = total_idle = dropped_dl = dropped_ul = 0
    warm_ms = []
    transition_ms = []

    for idx, ts in enumerate(range(-45, 1)):
        sc_ep = build_ntn_scenario(
            cfg19, sat_time_s=ts, epoch_id=idx, pass_offset_y_km=160.0,
            seed=42, custom_demands=(fixed_dem_dl, fixed_dem_ul),
        )
        if idx % 9 == 0:
            sol_cold = solve_cbh_alns(sc_ep, alns_budget_ms=80.0, seed=42 + idx)
            rep_cold = verify_schedule(sc_ep, sol_cold)
            if not rep_cold.feasible:
                raise RuntimeError(f"Cold start failed at epoch {idx}: {rep_cold.violations}")

        if prev_sol is None or prev_sc is None:
            sol_warm = sol_cold
            rep_warm = rep_cold
        else:
            sol_warm = warm_start_repair(sc_ep, prev_sol, alns_budget_ms=25.0, seed=42 + idx)
            rep_warm = verify_schedule(sc_ep, sol_warm)
            if not rep_warm.feasible:
                raise RuntimeError(f"Warm-start failed at epoch {idx}: {rep_warm.violations}")
            warm_ms.append(sol_warm.solve_time_s * 1000)
            t_transition = time.perf_counter()
            boundary = plan_pattern_transition(prev_sc, prev_sol, sc_ep, sol_warm)
            transition_ms.append((time.perf_counter() - t_transition) * 1000)
            if boundary.idle_slots:
                bridge_switches += 1
                total_idle += boundary.idle_slots
            else:
                direct_switches += 1
            dropped_dl += int(prev_sol.d_pdsch.sum() - boundary.last_old.d_pdsch.sum())
            dropped_ul += int(sol_warm.u_pusch.sum() - boundary.first_new.u_pusch.sum())
        prev_sol = sol_warm
        prev_sc = sc_ep
        if idx % 9 != 0:
            continue

        avg_elev = float(np.mean([b.elev_deg for b in sc_ep.beams]))
        avg_gb = float(np.mean([len(b.guard_band) for b in sc_ep.beams]))
        print(
            f"  Epoch {idx} (t={ts:+5.1f}s) | AvgElev={avg_elev:4.1f}° | AvgGB={avg_gb:.2f} | "
            f"IntEdges={len(sc_ep.interference_edges):2d} | "
            f"Cold: {rep_cold.total_satisfaction_pct:5.2f}% ({sol_cold.solve_time_s*1000:5.1f}ms) | "
            f"WarmStart: {rep_warm.total_satisfaction_pct:5.2f}% ({sol_warm.solve_time_s*1000:5.1f}ms)"
        )
        epoch_stats.append({
            "time_s": ts,
            "avg_elev": avg_elev,
            "avg_gb_width": avg_gb,
            "cold_sat": rep_cold.total_satisfaction_pct,
            "warm_sat": rep_warm.total_satisfaction_pct,
            "cold_ms": sol_cold.solve_time_s * 1000.0,
            "warm_ms": sol_warm.solve_time_s * 1000.0,
        })

    print(f"  -> Verified switches: {direct_switches} direct, {bridge_switches} guarded; "
          f"{total_idle} idle slots, {dropped_dl}/{dropped_ul} DL/UL unicast slots omitted")
    print(f"  -> Median warm solve: {np.median(warm_ms):.1f} ms | "
          f"Median transition planning: {np.median(transition_ms):.1f} ms")

    comp_path = os.path.join("results", "algorithm_comparison.png")
    plot_comparison(exp1_results, epoch_stats, comp_path)
    print(f"  -> Saved algorithm comparison chart: {comp_path}")
    print("\nALL EXPERIMENTS & STRICT CONSTRAINT VERIFICATIONS PASSED!")


if __name__ == "__main__":
    main()
