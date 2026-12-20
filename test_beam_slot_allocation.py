"""Regression tests for feasibility, pattern changes and experimental budgets."""

import random
from dataclasses import replace
from types import SimpleNamespace
from time import perf_counter
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import heuristic_solver
from budgeted_service_solver import improve_service_slots, prepare_service_quota
from heuristic_solver import (_ScheduleState, _common_channel_state, _service_quota_arrays,
                              solve_cbh_alns, solve_hybrid, solve_min_service_greedy,
                              solve_naive_greedy, warm_start_repair)
from lagrangian_solver import solve_lagrangian
from milp_solver import solve_milp
from ntn_geometry import NTNConfig, build_ntn_scenario
from run_full_pass_experiment import (beam_service_ratios, pick_fair_candidate, pick_service_candidate,
                                      service_ratio_upper_bound)
from run_large_pass_experiment import airtime_bound
from run_large_pass_pricing import price, pricing_constraints
from schedule_transition import measure_pattern_transition, plan_pattern_transition, verify_pattern_transition
from verifier import ScheduleSolution, verify_schedule


class BeamSlotTests(TestCase):
    def setUp(self):
        self.cfg = NTNConfig(num_rings_hex=0, m_dl=1, m_ul=1, n_dl_com=0, n_ul_com=0)

    def schedule(self, sc, dl=(), ul=(), pdsch=(), pusch=()):
        arrays = []
        for slots in (dl, ul, pdsch, pusch, (), ()):
            arr = np.zeros((sc.num_beams, sc.num_slots), dtype=np.int8)
            arr[0, list(slots)] = 1
            arrays.append(arr)
        return ScheduleSolution("test", *arrays)

    def test_invalid_values_are_rejected_before_casting(self):
        sc = build_ntn_scenario(self.cfg)
        sol = self.schedule(sc, dl=(0,))
        self.assertTrue(verify_schedule(sc, sol).feasible)
        for value in (257, 0.9, float("nan"), "1"):
            with self.subTest(value=value):
                sol.x_dl = sol.x_dl.astype(type(value))
                sol.x_dl[0, 0] = value
                self.assertFalse(verify_schedule(sc, sol).feasible)
                sol.x_dl = self.schedule(sc, dl=(0,)).x_dl

    def test_guard_envelope_includes_extremum_between_samples(self):
        cfg = replace(self.cfg, epoch_duration_s=10)
        sc = build_ntn_scenario(cfg, sat_time_s=-1.25, pass_offset_y_km=310.059073)
        self.assertEqual(sc.beams[0].delta_low, 34)
        report = verify_schedule(sc, self.schedule(sc, dl=(0,), ul=(34,)))
        self.assertTrue(any("(C4)" in item for item in report.violations))

    def test_coverage_is_required_throughout_the_epoch(self):
        cfg = replace(self.cfg, epoch_duration_s=10)
        with self.assertRaisesRegex(ValueError, "minimum service elevation"):
            build_ntn_scenario(cfg, sat_time_s=-124)
        build_ntn_scenario(cfg, sat_time_s=-119)

    def test_whole_beam_coverage_respects_the_fixed_grid_selection(self):
        cfg = replace(self.cfg, num_rings_hex=1, epoch_duration_s=0)
        selected = (0, 3, 4)
        at_nadir = build_ntn_scenario(cfg, sat_time_s=0, pass_offset_y_km=0, beam_ids=selected,
                                      whole_beam_coverage=True)
        self.assertEqual(tuple(b.beam_id for b in at_nadir.beams), selected)
        boundary = dict(sat_time_s=123, pass_offset_y_km=0, beam_ids=(0,), allow_partial_coverage=True)
        self.assertEqual(build_ntn_scenario(cfg, **boundary).num_beams, 1)
        self.assertEqual(build_ntn_scenario(cfg, **boundary, whole_beam_coverage=True).num_beams, 0)

    def test_partial_coverage_retains_grid_ids_and_warm_starts_added_beams(self):
        cfg = replace(self.cfg, num_rings_hex=2, m_dl=4, m_ul=4, gamma_min_deg=6.5, n_dl_com=1, n_ul_com=1)
        demand = np.arange(1, 20, dtype=float)
        early = build_ntn_scenario(cfg, sat_time_s=-123.48, pass_offset_y_km=0,
                                   custom_demands=(demand, demand), allow_partial_coverage=True)
        later = build_ntn_scenario(cfg, sat_time_s=-116, pass_offset_y_km=0,
                                   custom_demands=(demand, demand), allow_partial_coverage=True)
        early_ids = {beam.beam_id for beam in early.beams}
        self.assertLess(early_ids, {beam.beam_id for beam in later.beams})
        self.assertTrue(all(b.demand_dl_kbits == demand[b.beam_id] for b in early.beams))
        self.assertEqual(early.interference_dl.shape, (len(early_ids), len(early_ids)))
        first = solve_naive_greedy(early)
        next_sol = warm_start_repair(later, first, alns_budget_ms=0, previous_scenario=early)
        self.assertTrue(verify_schedule(later, next_sol).feasible)
        bridge = plan_pattern_transition(early, first, later, next_sol, guard_alignment_slots=later.num_slots)
        self.assertEqual(bridge.idle_slots % later.num_slots, 0)
        self.assertEqual(verify_pattern_transition(early, first, later, next_sol, bridge), [])

    def test_rates_scale_with_slot_duration(self):
        fast = build_ntn_scenario(self.cfg).beams[0]
        slow = build_ntn_scenario(replace(self.cfg, scs_khz=60)).beams[0]
        self.assertAlmostEqual(slow.rate_dl_mbps_slot, 2 * fast.rate_dl_mbps_slot)
        self.assertAlmostEqual(slow.rate_ul_mbps_slot, 2 * fast.rate_ul_mbps_slot)

    def test_common_channel_fallback_and_infeasible_error(self):
        cfg = replace(self.cfg, n_dl_com=150, n_ul_com=1, paired_common_channels=False)
        sc = build_ntn_scenario(cfg, demand_scale_dl=0, demand_scale_ul=0)
        sol = solve_naive_greedy(sc)
        recovered = solve_lagrangian(sc, max_iters=1, max_workers=1).best_solution
        self.assertTrue(verify_schedule(sc, sol).feasible)
        self.assertTrue(verify_schedule(sc, recovered).feasible)
        old = solve_cbh_alns(build_ntn_scenario(self.cfg), alns_budget_ms=0)
        self.assertTrue(verify_schedule(sc, warm_start_repair(sc, old, alns_budget_ms=0)).feasible)
        impossible = build_ntn_scenario(replace(cfg, n_ul_com=161))
        with self.assertRaisesRegex(RuntimeError, "common-channel"):
            solve_naive_greedy(impossible)

    def test_alns_budget_starts_after_construction(self):
        sc = build_ntn_scenario(self.cfg, demand_scale_dl=5, demand_scale_ul=5)
        pack = heuristic_solver._pack_coupled_bursts_for_beam
        now = 0.0

        def clock():
            nonlocal now
            now += 0.00002
            return now

        def pack_with_slow_construction(*args, **kwargs):
            nonlocal now
            result = pack(*args, **kwargs)
            if kwargs.get("rng") is None:
                now += 1.0
            return result

        with (patch.object(heuristic_solver, "time", SimpleNamespace(perf_counter=clock)),
              patch.object(heuristic_solver, "_pack_coupled_bursts_for_beam", side_effect=pack_with_slow_construction)):
            sol = solve_cbh_alns(sc, alns_budget_ms=120)
        self.assertGreater(sol.alns_iterations, 0)
        self.assertTrue(verify_schedule(sc, sol).feasible)
        self.assertEqual(solve_cbh_alns(sc, alns_budget_ms=0).alns_iterations, 0)

    def test_zero_ack_capacity_supports_ul_only(self):
        sc = build_ntn_scenario(replace(self.cfg, c_ack=0))
        sol = solve_cbh_alns(sc, alns_budget_ms=0)
        self.assertTrue(verify_schedule(sc, sol).feasible)
        self.assertEqual(sol.d_pdsch.sum(), 0)
        self.assertGreater(sol.u_pusch.sum(), 0)

    def test_transition_uses_real_boundary_slots(self):
        cfg = replace(self.cfg, n_dl_com=1, n_ul_com=1, paired_common_channels=False)
        old_sc = build_ntn_scenario(cfg, sat_time_s=-45)
        new_sc = build_ntn_scenario(cfg, sat_time_s=-44)
        t = 155
        s = t + min(new_sc.beams[0].guard_band) - new_sc.num_slots
        ack = old_sc.w_ack[t][0]
        dci = new_sc.w_dci[s][0]
        old = self.schedule(old_sc, dl=(0, t), ul=(0, ack), pdsch=(t,))
        new = self.schedule(new_sc, dl=(0, dci), ul=(0, s), pusch=(s,))
        for sol in (old, new):
            sol.c_dl[0, 0] = sol.c_ul[0, 0] = 1
        self.assertTrue(verify_schedule(old_sc, old).feasible)
        self.assertTrue(verify_schedule(new_sc, new).feasible)
        issues = verify_pattern_transition(old_sc, old, new_sc, new)
        for kind in ("HD-FDD", "Missing DCI", "Missing HARQ-ACK"):
            self.assertTrue(any(kind in message for message in issues), issues)
        plan = plan_pattern_transition(old_sc, old, new_sc, new)
        self.assertGreater(plan.idle_slots, 0)
        self.assertEqual(plan.last_old.d_pdsch.sum(), 0)
        self.assertEqual(plan.first_new.u_pusch.sum(), 0)
        self.assertEqual(plan.last_old.c_ul.sum(), 1)
        self.assertEqual(plan.first_new.c_dl.sum(), 1)
        self.assertEqual(verify_pattern_transition(old_sc, old, new_sc, new, plan), [])

    def test_transition_checks_shared_ack_capacity(self):
        sc = build_ntn_scenario(replace(self.cfg, c_ack=1))
        old = self.schedule(sc, dl=(146,), ul=(74,), pdsch=(146,))
        new = self.schedule(sc, dl=(8,), ul=(74,), pdsch=(8,))
        self.assertEqual(verify_pattern_transition(sc, old, sc, new), ["HARQ-ACK over capacity: 1"])
        metrics = measure_pattern_transition(sc, old, sc, new)
        self.assertFalse(metrics.feasible)
        self.assertEqual((metrics.missing_ack, metrics.excess_ack), (0, 1))
        plan = plan_pattern_transition(sc, old, sc, new)
        reused = plan_pattern_transition(sc, old, sc, new,
                                         verified_reports=(verify_schedule(sc, old), verify_schedule(sc, new)))
        self.assertEqual(verify_pattern_transition(sc, old, sc, new, plan), [])
        self.assertEqual(reused.idle_slots, plan.idle_slots)
        np.testing.assert_array_equal(reused.last_old.d_pdsch, plan.last_old.d_pdsch)
        self.assertEqual(plan_pattern_transition(sc, new, sc, new).idle_slots, 0)

    def test_beam_leaving_coverage_drains_ack_before_exit(self):
        sc = build_ntn_scenario(self.cfg)
        outside = replace(sc, beams=[], interference_dl=None, interference_ul=None)
        empty = ScheduleSolution("outside", *(np.zeros((0, sc.num_slots), dtype=np.int8) for _ in range(6)))
        old = self.schedule(sc, dl=(146,), ul=(74,), pdsch=(146,))
        self.assertEqual(measure_pattern_transition(sc, old, outside, empty).missing_ack, 1)
        plan = plan_pattern_transition(sc, old, outside, empty)
        self.assertEqual(plan.last_old.d_pdsch.sum(), 0)
        self.assertEqual(verify_pattern_transition(sc, old, outside, empty, plan), [])

    def test_neighborhood_can_free_unicast_while_freezing_public_slots(self):
        cfg = replace(self.cfg, cyclic=False, cycle_slots=90, n_dl_com=1, n_ul_com=1)
        sc = build_ntn_scenario(cfg, custom_demands=(np.ones(1), np.ones(1)))
        initial = self.schedule(sc, dl=(23,), ul=(89,))
        initial.c_dl[0, 23] = initial.c_ul[0, 89] = 1
        self.assertTrue(verify_schedule(sc, initial).feasible)
        updated = solve_milp(sc, time_limit_s=1, mip_rel_gap=0, fixed_pattern=(initial, ()), freeze_common_slots=True)
        report = verify_schedule(sc, updated)
        self.assertTrue(report.feasible)
        np.testing.assert_array_equal(updated.c_dl, initial.c_dl)
        np.testing.assert_array_equal(updated.c_ul, initial.c_ul)
        self.assertEqual(report.total_satisfaction_pct, 100)
        self.assertIsNone(updated.upper_bound)
        self.assertAlmostEqual(updated.neighborhood_upper_bound, report.objective)

    def test_ssb_window_and_forward_prach_pair_are_enforced(self):
        cfg = replace(self.cfg, n_dl_com=1, n_ul_com=1)
        sc = build_ntn_scenario(cfg, demand_scale_dl=0, demand_scale_ul=0)
        self.assertEqual(build_ntn_scenario(replace(cfg, scs_khz=60)).ssb_window_slots, 20)
        with self.assertRaisesRegex(ValueError, "SSB window"):
            build_ntn_scenario(replace(cfg, ssb_window_ms=5.5))
        for solve in (solve_naive_greedy, solve_milp):
            sol = solve(sc)
            self.assertTrue(verify_schedule(sc, sol).feasible)
            t, s = int(np.flatnonzero(sol.c_dl[0])[0]), int(np.flatnonzero(sol.c_ul[0])[0])
            self.assertLess(t, 40)
            self.assertGreaterEqual(s - t, sc.prach_delay_slots(0))
        invalid = self.schedule(sc, dl=(40,), ul=(0,))
        invalid.c_dl[0, 40] = invalid.c_ul[0, 0] = 1
        violations = verify_schedule(sc, invalid).violations
        self.assertTrue(any("C8-SSB" in msg for msg in violations))
        self.assertTrue(any("C8-PRACH" in msg for msg in violations))

    def test_cumulative_interference_blocks_sum_of_individually_legal_links(self):
        cfg = replace(self.cfg, num_rings_hex=1, m_dl=3, m_ul=3, gamma_min_deg=0,
                      cyclic=False, cycle_slots=2, c_ack=0)
        leakage = np.zeros((7, 7))
        leakage[0, 1:3] = 0.15
        dem_ul = np.array([100, 100, 100, 0, 0, 0, 0])
        sc = build_ntn_scenario(cfg, custom_demands=(np.zeros(7), dem_ul),
                                custom_interference=(np.zeros((7, 7)), leakage))
        sc.w_dci = [[], [0]]
        st = _ScheduleState(sc)
        st.add_illum_ul(0, 1)
        self.assertTrue(st.can_illum_ul(1, 1))
        st.add_illum_ul(1, 1)
        self.assertFalse(st.can_illum_ul(2, 1))
        st.remove_illum_ul(1, 1)
        self.assertTrue(st.can_illum_ul(2, 1))
        st.add_illum_ul(1, 1)
        st.add_illum_ul(2, 1)
        self.assertIn("C9-UL", " ".join(verify_schedule(sc, st.to_solution("test", 0)).violations))
        sol = solve_milp(sc)
        self.assertTrue(verify_schedule(sc, sol).feasible)
        self.assertEqual(sol.u_pusch.sum(), 2)

    def test_fair_objective_changes_exact_allocation_and_reports_matching_bound(self):
        cfg = replace(self.cfg, num_rings_hex=1, m_dl=2, gamma_min_deg=0,
                      cyclic=False, cycle_slots=3, c_ack=0, fairness_weight=0.5,
                      interference_reference_leakage=0)
        dem_ul = np.array([4, 4, 0, 0, 0, 0, 0])
        sc = build_ntn_scenario(cfg, custom_demands=(np.zeros(7), dem_ul))
        sc.w_dci = [[], [0], [0]]
        sc.beams[0].rate_ul_mbps_slot = 1.1
        sc.beams[1].rate_ul_mbps_slot = 1.0
        pure = solve_milp(replace(sc, config=replace(cfg, fairness_weight=0)), mip_rel_gap=0)
        fair = solve_milp(sc, mip_rel_gap=0)
        self.assertEqual(pure.u_pusch[0].sum(), 2)
        self.assertEqual(fair.u_pusch[0].sum(), 1)
        report = verify_schedule(sc, fair)
        self.assertTrue(report.feasible)
        self.assertEqual(report.min_satisfaction_pct, 25)
        self.assertAlmostEqual(report.objective, fair.upper_bound)
        dual = solve_lagrangian(sc, max_iters=1, max_workers=1)
        self.assertGreaterEqual(dual.best_dual_ub + 1e-6, report.objective)
        hybrid = solve_hybrid(sc, neighborhood_time_s=0.5)
        self.assertTrue(verify_schedule(sc, hybrid).feasible)
        self.assertIsNone(hybrid.upper_bound)

    def test_max_min_repair_respects_the_steady_throughput_floor(self):
        cfg = replace(self.cfg, num_rings_hex=1, m_dl=2, gamma_min_deg=0,
                      cyclic=False, cycle_slots=3, c_ack=0, interference_reference_leakage=0)
        sc = build_ntn_scenario(cfg, custom_demands=(np.zeros(7), np.array([4, 4, 0, 0, 0, 0, 0])))
        sc.w_dci = [[], [0], [0]]
        sc.beams[0].rate_ul_mbps_slot = 1.1
        sc.beams[1].rate_ul_mbps_slot = 1.0
        for floor, expected in [(2.0, 25), (2.19, 0)]:
            with self.subTest(floor=floor):
                sol = solve_milp(sc, mip_rel_gap=0, fairness_throughput_floor_kbits=floor)
                report = verify_schedule(sc, sol)
                self.assertTrue(report.feasible)
                self.assertGreaterEqual(report.served_ul_kbits, floor)
                self.assertEqual(report.min_satisfaction_pct, expected)
                self.assertIsNone(sol.upper_bound)

    def test_zenith_candidate_prefers_fairness_within_net_throughput_budget(self):
        scores = [(100, 41), (98.8, 90), (99.2, 73), (99.5, 73)]
        self.assertEqual(pick_fair_candidate(scores, 0.99), 3)

    def test_hard_service_floor_aggregates_a_beams_directions(self):
        cfg = replace(self.cfg, cyclic=False, cycle_slots=3, c_ack=0)
        sc = build_ntn_scenario(cfg, custom_demands=(np.array([4.0]), np.array([4.0])))
        sc.w_dci = [[], [0], [0]]
        sc.beams[0].rate_dl_mbps_slot = 1
        sc.beams[0].rate_ul_mbps_slot = 1
        for sol in (solve_milp(sc, min_beam_service_ratio=0.25), solve_min_service_greedy(sc, 0.25),
                    solve_min_service_greedy(sc, 0.25, interleave=True),
                    solve_min_service_greedy(sc, 0.25, interleave=True, uplink_first=True)):
            report = verify_schedule(sc, sol, min_beam_service_ratio=0.25)
            self.assertTrue(report.feasible, report.violations)
            self.assertEqual(report.served_dl_kbits, 0)
            self.assertEqual(report.served_ul_kbits, 2)
            self.assertIn("(C10)", " ".join(verify_schedule(sc, sol, min_beam_service_ratio=0.30).violations))
        self.assertTrue(solve_milp(sc, min_beam_service_ratio=0.30).status.startswith("FAILED"))
        self.assertAlmostEqual(service_ratio_upper_bound(sc), 0.75)

    def test_net_service_limits_each_beam_and_has_an_explicit_failed_admission(self):
        delivered = np.array([[3, 0], [4, 4], [0, 0]])
        offered = np.array([[4, 2], [4, 4], [0, 0]])
        np.testing.assert_array_equal(beam_service_ratios(delivered, offered), [0.5, 1.0, 1.0])
        scores = [(100, 49), (96, 52), (97, 50)]
        self.assertEqual(pick_service_candidate(scores, 50), (2, True))
        self.assertEqual(pick_service_candidate(scores, 53), (1, False))

    def test_pricing_bounds_a_weighted_set_with_cumulative_interference(self):
        sc = build_ntn_scenario(replace(self.cfg, num_rings_hex=1, m_dl=3))
        weights = np.full((3, 3), 0.15)
        np.fill_diagonal(weights, 0)
        sc = replace(sc, beams=sc.beams[:3], interference_edges=[], cliques=[], interference_dl=weights)
        constraints, capacity = pricing_constraints(sc, 0)
        selected, bound = price(np.array([7.0, 5.0, 4.0]), constraints, capacity, 1.0)
        self.assertEqual(selected, (0, 1))
        self.assertEqual(capacity, 2)
        self.assertGreaterEqual(bound, 12)
        self.assertLess(bound, 12.001)

    def test_ack_certificate_is_checked_and_stale_values_trigger_matching(self):
        sc = build_ntn_scenario(replace(self.cfg, c_ack=1))
        sc.beams[0].guard_band = set()
        sc.w_ack[0] = [2, 3]
        sc.w_ack[1] = [2, 3]
        sol = self.schedule(sc, dl=(0, 1), ul=(2, 3), pdsch=(0, 1))
        slots = np.full((1, sc.num_slots), -1, dtype=int)
        slots[0, :2] = [3, 2]
        good = verify_schedule(sc, replace(sol, ack_slots=slots))
        self.assertTrue(good.feasible, good.violations)
        self.assertEqual(good.ack_matches, [{0: 3, 1: 2}])
        slots[0, 1] = 3
        rerouted = verify_schedule(sc, replace(sol, ack_slots=slots))
        self.assertTrue(rerouted.feasible, rerouted.violations)
        self.assertEqual(set(rerouted.ack_matches[0].values()), {2, 3})

    def test_slot_repair_exchanges_one_blocking_beam_for_two(self):
        cfg = replace(self.cfg, num_rings_hex=1, m_dl=2, m_ul=2, c_ack=1, cyclic=False, cycle_slots=4,
                      gamma_min_deg=0, interference_reference_leakage=0)
        sc = build_ntn_scenario(cfg, custom_demands=(np.ones(7), np.zeros(7)))
        sc = replace(sc, beams=sc.beams[:3], interference_edges=[(0, 1), (0, 2)], cliques=[[0, 1], [0, 2]],
                     interference_dl=None, interference_ul=None)
        sc.w_ack = [[1, 2, 3], [], [], []]
        for beam in sc.beams:
            beam.guard_band = set()
            beam.rate_dl_mbps_slot = 1
        quota = prepare_service_quota(sc, 0, seed=42)
        st = quota.initial
        st.set_pdsch(0, 0, 3)
        st.add_illum_ul(1, 1)
        st.add_illum_ul(2, 2)
        repaired, swaps = improve_service_slots(st, quota, perf_counter() + 1)
        self.assertEqual(swaps, 1)
        self.assertEqual(repaired.d_pdsch[:, 0].tolist(), [0, 1, 1])
        report = verify_schedule(sc, repaired.to_solution("repaired", 0, ack_certificate=True))
        self.assertTrue(report.feasible, report.violations)

    def test_slot_repair_accepts_profitable_one_for_one_swap(self):
        cfg = replace(self.cfg, num_rings_hex=1, m_dl=1, m_ul=2, c_ack=1, cyclic=False, cycle_slots=4,
                      gamma_min_deg=0, interference_reference_leakage=0)
        sc = build_ntn_scenario(cfg, custom_demands=(np.array([1.0, 3.0, 0, 0, 0, 0, 0]), np.zeros(7)))
        sc = replace(sc, beams=sc.beams[:2], interference_edges=[], cliques=[],
                     interference_dl=None, interference_ul=None)
        sc.w_ack = [[1, 2], [], [], []]
        sc.beams[0].guard_band = set()
        sc.beams[1].guard_band = set()
        sc.beams[0].rate_dl_mbps_slot = 1.0
        sc.beams[1].rate_dl_mbps_slot = 3.0
        quota = prepare_service_quota(sc, 0, seed=42)
        st = quota.initial
        st.set_pdsch(0, 0, 1)
        st.add_illum_ul(1, 2)
        repaired, swaps = improve_service_slots(st, quota, perf_counter() + 1)
        self.assertEqual(swaps, 1)
        self.assertEqual(repaired.d_pdsch[:, 0].tolist(), [0, 1])
        report = verify_schedule(sc, repaired.to_solution("repaired", 0, ack_certificate=True))
        self.assertTrue(report.feasible, report.violations)
        self.assertAlmostEqual(report.served_dl_kbits, 3.0)


    def test_fuzz_small_scenarios_and_incremental_state(self):
        rng = random.Random(20261220)
        checked = 0
        for trial in range(12):
            paired = rng.choice([True, False])
            if paired:
                n_dl = n_ul = rng.choice([0, 1])
            else:
                n_dl, n_ul = rng.choice([0, 1]), rng.choice([0, 1])
            cfg = NTNConfig(
                num_rings_hex=1, cycle_slots=100, m_dl=rng.randint(1, 3), m_ul=rng.randint(1, 3),
                gamma_min_deg=rng.choice([0.0, 6.5]), cyclic=True,
                c_ack=rng.choice([None, 0, 1, 3]), n_dl_com=n_dl, n_ul_com=n_ul,
                paired_common_channels=paired, fairness_weight=0, epoch_duration_s=0.2,
                k1_candidates=(1, 2, 4), k2_candidates=(1, 2, 3, 4, 6),
            )
            try:
                sc = build_ntn_scenario(cfg, sat_time_s=-10, pass_offset_y_km=0, seed=100 + trial,
                                        demand_scale_dl=0.4, demand_scale_ul=0.3,
                                        allow_partial_coverage=True)
            except ValueError:
                continue
            for sol in (
                solve_naive_greedy(sc, seed=trial),
                solve_cbh_alns(sc, alns_budget_ms=0, seed=trial),
                solve_min_service_greedy(sc, 0.0, seed=trial),
                solve_min_service_greedy(sc, 0.2, seed=trial, interleave=True,
                                         uplink_first=bool(trial % 2)),
            ):
                self.assertTrue(verify_schedule(sc, sol).feasible)
            demands, rates, targets, reserve = _service_quota_arrays(sc, 0.2)
            np.testing.assert_allclose(targets, 0.2 * demands.sum(axis=1))
            np.testing.assert_allclose(reserve, np.ceil(0.2 * demands / np.maximum(1e-9, rates)))
            st = _common_channel_state(sc, np.random.default_rng(trial))
            for _ in range(40):
                b, t, direction = rng.randrange(st.B), rng.randrange(st.T), rng.randrange(2)
                if direction == 0 and st.can_illum_dl(b, t):
                    st.add_illum_dl(b, t)
                elif direction == 1 and st.can_illum_ul(b, t):
                    st.add_illum_ul(b, t)
            if sc.interference_dl is not None:
                np.testing.assert_allclose(st.dl_load.T, sc.interference_dl @ st.x_dl, atol=1e-12)
                np.testing.assert_allclose(st.ul_load.T, sc.interference_ul @ st.x_ul, atol=1e-12)
            report = verify_schedule(sc, st.to_solution("fuzz", 0, ack_certificate=True))
            self.assertTrue(report.feasible, report.violations)
            for b in range(st.B):
                for t in range(st.T):
                    if st.x_dl[b, t] and not st.c_dl[b, t] and rng.random() < 0.3:
                        st.remove_illum_dl(b, t)
                    if st.x_ul[b, t] and not st.c_ul[b, t] and rng.random() < 0.3:
                        st.remove_illum_ul(b, t)
            report = verify_schedule(sc, st.to_solution("fuzz-removed", 0, ack_certificate=True))
            self.assertTrue(report.feasible, report.violations)
            checked += 1
        self.assertGreaterEqual(checked, 4)

    def test_incremental_interference_load_matches_matrix_product(self):
        cfg = replace(self.cfg, num_rings_hex=1, m_dl=4, m_ul=4, gamma_min_deg=6.5, n_dl_com=1, n_ul_com=1)
        sc = build_ntn_scenario(cfg, sat_time_s=-10, pass_offset_y_km=0)
        quota = prepare_service_quota(sc, 0.30, seed=42)
        seed = quota.seed(False, perf_counter() + 5, interference_margin=True)
        self.assertIsNotNone(seed)
        state = quota.finish(seed, False, perf_counter() + 5, interference_margin=True)
        self.assertIsNotNone(state)
        repaired, _ = improve_service_slots(state, quota, perf_counter() + 2)
        np.testing.assert_allclose(repaired.dl_load.T, sc.interference_dl @ repaired.x_dl, atol=1e-12)
        np.testing.assert_allclose(repaired.ul_load.T, sc.interference_ul @ repaired.x_ul, atol=1e-12)
        report = verify_schedule(sc, repaired.to_solution("dyn", 0, ack_certificate=True), min_beam_service_ratio=0.30)
        self.assertTrue(report.feasible, report.violations)

    def test_airtime_bound_respects_non_cyclic_guard_relaxation(self):
        cfg = replace(self.cfg, cyclic=False, cycle_slots=4, c_ack=1, gamma_min_deg=0, interference_reference_leakage=0)
        sc = build_ntn_scenario(cfg, custom_demands=(np.array([4.0]), np.array([4.0])))
        sc.beams[0].guard_band = {1}
        sc.beams[0].rate_dl_mbps_slot = 1.0
        sc.beams[0].rate_ul_mbps_slot = 1.0
        bound, _, _ = airtime_bound(sc)
        self.assertIsNotNone(bound)
        self.assertAlmostEqual(bound, 8.0)

    def test_pricing_in_empty_directory_and_failed_run_preserves_previous_file(self):
        import csv
        from contextlib import chdir
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import run_large_pass_pricing as pricing

        with TemporaryDirectory() as folder, chdir(folder), patch("sys.argv", ["pricing"]):
            with patch.object(pricing, "bound_epoch", return_value=(120, 110, 100, 4)):
                pricing.main()
            path = Path("results/large_pass_pricing_bounds.csv")
            saved = path.read_text()
            rows = list(csv.DictReader(saved.splitlines()))
            self.assertEqual([int(r["epoch"]) for r in rows], [7, 33, 62, 91, 117])
            self.assertEqual([float(r["mid_s"]) for r in rows], [-110, -58, 0, 58, 110])
            with patch.object(pricing, "bound_epoch", side_effect=RuntimeError("solver failed")):
                with self.assertRaisesRegex(RuntimeError, "solver failed"):
                    pricing.main()
            self.assertEqual(path.read_text(), saved)

    def test_budgeted_pair_requires_matching_start(self):
        from run_large_pass_experiment import Candidate, Epoch, choose_budgeted

        sc = build_ntn_scenario(self.cfg)
        old_sol = self.schedule(sc)
        old = Epoch(sc, 100, [Candidate(old_sol, verify_schedule(sc, old_sol), "outside", 0)])
        new = Epoch(sc, 100)
        control = choose_budgeted(old, new, "budget_service", 0.30, 1000, 0)
        new.decisions["budget_service"] = control
        choose_budgeted(old, new, "local_service", 0.30, 1000, 0)
        self.assertEqual(new.budget_stats["local_service"]["initial_source"], "dynamic_dl")
        new.pool[control[0]].pattern.x_dl[0, 0] ^= 1
        with self.assertRaisesRegex(RuntimeError, "Unmatched exchange ablation"):
            choose_budgeted(old, new, "local_service", 0.30, 1000, 0)

    def test_steady_latency_charges_geometry_and_logs_overruns(self):
        from run_sensitivity_experiments import steady_methods
        sc = build_ntn_scenario(self.cfg)
        rows = list(steady_methods(sc, 50, 0, 0.3, geometry_ms=55, budget_ms=50, lns_ms=0))
        self.assertEqual(len(rows), 5)
        for method, sol, elapsed, info in rows:
            self.assertGreaterEqual(elapsed, 55)
            self.assertEqual(info["deadline_missed"], 1)
            self.assertTrue(verify_schedule(sc, sol).feasible)
        self.assertGreater(rows[2][2], rows[1][2])
        self.assertEqual(rows[-1][3]["swaps"], 0)
