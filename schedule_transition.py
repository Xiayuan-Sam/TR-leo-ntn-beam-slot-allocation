"""Check and plan a switch between two independently feasible cyclic patterns."""

from dataclasses import dataclass, replace

import numpy as np

from ntn_geometry import NTNScenario
from verifier import ScheduleSolution, VerificationReport, verify_schedule


@dataclass
class PatternTransition:
    """Play last_old, idle for idle_slots, then play first_new and repeat the new pattern."""

    last_old: ScheduleSolution
    first_new: ScheduleSolution
    idle_slots: int = 0


@dataclass(frozen=True)
class TransitionReport:
    hd_fdd_pairs: int
    missing_dci: int
    missing_ack: int
    excess_ack: int

    @property
    def feasible(self) -> bool:
        return not any((self.hd_fdd_pairs, self.missing_dci, self.missing_ack, self.excess_ack))

    @property
    def violations(self) -> list[str]:
        return [f"{label}: {count}" for label, count in (
            ("Cross-pattern HD-FDD collisions", self.hd_fdd_pairs), ("Missing DCI", self.missing_dci),
            ("Missing HARQ-ACK", self.missing_ack), ("HARQ-ACK over capacity", self.excess_ack),
        ) if count]


def _prepare_boundary(old_sc: NTNScenario, old: ScheduleSolution, new_sc: NTNScenario, new: ScheduleSolution,
                      reports: tuple[VerificationReport, VerificationReport] | None = None):
    if (not old_sc.config.cyclic or not new_sc.config.cyclic
            or old_sc.num_slots != new_sc.num_slots
            or old_sc.config.t_slot_ms != new_sc.config.t_slot_ms):
        raise ValueError("Pattern switching requires compatible cyclic slot grids.")
    old_report, new_report = reports if reports is not None else (verify_schedule(old_sc, old), verify_schedule(new_sc, new))
    for report in (old_report, new_report):
        if not report.feasible:
            raise ValueError(f"Cannot switch an infeasible pattern: {report.violations}")

    T = old_sc.num_slots
    old_indices = {b.beam_id: i for i, b in enumerate(old_sc.beams)}
    new_indices = {b.beam_id: i for i, b in enumerate(new_sc.beams)}
    links = []
    for beam_id in old_indices.keys() | new_indices.keys():
        i, j = old_indices.get(beam_id), new_indices.get(beam_id)
        guard = range(0)
        if i is not None and j is not None:
            a, b = old_sc.beams[i], new_sc.beams[j]
            if not np.array_equal(a.ecef_km, b.ecef_km):
                raise ValueError("Matching beam IDs must refer to the same ground position.")
            guard = range(min(a.delta_low, b.delta_low), max(a.delta_high, b.delta_high) + 1)
        links.append((i, j, guard))
    if any(guard.start <= -T or guard.stop > T for _, _, guard in links):
        raise ValueError("Switching requires guard offsets shorter than a cycle.")

    return links, old_report.ack_matches, new_report.ack_matches


def _measure_boundary(new_sc, boundary, links, old_ack, new_ack) -> TransitionReport:
    old, new = boundary.last_old, boundary.first_new
    T = new_sc.num_slots
    idle = boundary.idle_slots
    collisions = missing_dci = missing_ack = excess_ack = 0
    for i, j, guard in links:
        # Each offset with magnitude > idle spans the splice in |offset| - idle positions.
        for offset in guard:
            width = abs(offset) - idle
            if width > 0:
                earlier, later = ((old.x_dl, new.x_ul) if offset > 0 else (old.x_ul, new.x_dl))
                collisions += int(np.count_nonzero(np.logical_and(earlier[i, -width:], later[j, :width])))

        if j is not None:
            for s in np.flatnonzero(new.u_pusch[j]):
                if not any(new.x_dl[j, t] if t < s else i is not None and t + idle < T and old.x_dl[i, t + idle]
                           for t in new_sc.w_dci[s]):
                    missing_dci += 1

        # Anchor assignments for the old steady pattern are kept until the switch.
        # Count the old ACKs that enter the first new cycle together with its same-cycle ACKs.
        # Its outgoing ACKs still compete with same-cycle ACKs in the next steady cycle.
        load = np.zeros(T, dtype=int)
        if j is not None:
            for t, s in new_ack[j].items():
                if s > t and new.d_pdsch[j, t]:
                    load[s] += 1
        if i is not None:
            for t, s in old_ack[i].items():
                if s >= t or not old.d_pdsch[i, t]:
                    continue
                if j is None or s < idle or not new.x_ul[j, s - idle]:
                    missing_ack += 1
                else:
                    load[s - idle] += 1
        if new_sc.config.c_ack is not None:
            excess_ack += int(np.maximum(load - new_sc.config.c_ack, 0).sum())

    return TransitionReport(collisions, missing_dci, missing_ack, excess_ack)


def measure_pattern_transition(
    old_sc: NTNScenario, old: ScheduleSolution, new_sc: NTNScenario, new: ScheduleSolution,
    boundary: PatternTransition | None = None,
) -> TransitionReport:
    """Measure the switch with fixed steady-state ACK matches and absolute boundary timing."""
    links, old_ack, new_ack = _prepare_boundary(old_sc, old, new_sc, new)
    if boundary is None:
        boundary = PatternTransition(old, new)
    if boundary.idle_slots < 0:
        raise ValueError("Transition idle slots must be nonnegative.")
    for steady, edge in ((old, boundary.last_old), (new, boundary.first_new)):
        for field in ("x_dl", "x_ul", "c_dl", "c_ul"):
            if not np.array_equal(getattr(steady, field), getattr(edge, field)):
                raise ValueError("Transition cycles must preserve illumination and common channels.")
        for field in ("d_pdsch", "u_pusch"):
            data = np.asarray(getattr(edge, field))
            if data.shape != getattr(steady, field).shape or not np.all((data == 0) | (data == getattr(steady, field))):
                raise ValueError("Transition cycles may only omit previously scheduled unicast data.")
    return _measure_boundary(new_sc, boundary, links, old_ack, new_ack)


def verify_pattern_transition(
    old_sc: NTNScenario, old: ScheduleSolution, new_sc: NTNScenario, new: ScheduleSolution,
    boundary: PatternTransition | None = None,
) -> list[str]:
    return measure_pattern_transition(old_sc, old, new_sc, new, boundary).violations


def drain_outgoing_pdsch(old: ScheduleSolution, ack_matches: list[dict[int, int]]) -> ScheduleSolution:
    """Omit PDSCH whose selected ACK would cross the end of the cycle."""
    data = old.d_pdsch.copy()
    for b, matching in enumerate(ack_matches):
        for t, s in matching.items():
            if s < t:
                data[b, t] = 0
    return replace(old, d_pdsch=data)


def plan_pattern_transition(
    old_sc: NTNScenario, old: ScheduleSolution, new_sc: NTNScenario, new: ScheduleSolution,
    *, guard_alignment_slots: int = 1,
    verified_reports: tuple[VerificationReport, VerificationReport] | None = None,
) -> PatternTransition:
    """Plan a checked transition. Precomputed reports must belong to these exact steady patterns."""
    if guard_alignment_slots < 1:
        raise ValueError("Guard alignment must be positive.")
    links, old_ack, new_ack = _prepare_boundary(old_sc, old, new_sc, new, verified_reports)
    direct = PatternTransition(old, new)
    if _measure_boundary(new_sc, direct, links, old_ack, new_ack).feasible:
        return direct

    new_data = new.u_pusch.copy()
    for b in range(new_sc.num_beams):
        for s in np.flatnonzero(new_data[b]):
            if not any(t < s and new.x_dl[b, t] for t in new_sc.w_dci[s]):
                new_data[b, s] = 0
    min_idle = max((max(abs(g.start), abs(g.stop - 1)) for _, _, g in links if g), default=0)
    idle = (min_idle + guard_alignment_slots - 1) // guard_alignment_slots * guard_alignment_slots
    boundary = PatternTransition(drain_outgoing_pdsch(old, old_ack), replace(new, u_pusch=new_data), idle)
    report = _measure_boundary(new_sc, boundary, links, old_ack, new_ack)
    if not report.feasible:
        raise RuntimeError(f"Cannot construct a feasible pattern transition: {report.violations}")
    return boundary
