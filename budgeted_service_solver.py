"""Shared interleaved quota construction and local service-preserving slot repair."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from heuristic_solver import (_ScheduleState, _common_channel_state, _fill_interleaved_slots,
                              _find_best_ack_slot, _find_best_dci_slot, _service_quota_arrays)
from ntn_geometry import NTNScenario


@dataclass
class ServiceQuota:
    initial: _ScheduleState
    demands: np.ndarray
    rates: np.ndarray
    targets: np.ndarray
    caps: np.ndarray
    reserve_caps: np.ndarray

    def seed(self, uplink_first: bool, deadline: float, *, interference_margin: bool = False) -> _ScheduleState | None:
        state = self.initial.clone()
        for caps in (self.reserve_caps, self.caps):
            if not _fill_interleaved_slots(state, self.demands, self.rates, caps, self.caps,
                                           self.targets, uplink_first,
                                           interference_margin=interference_margin, deadline=deadline):
                return None
        return state

    def finish(self, seed: _ScheduleState, uplink_first: bool, deadline: float,
               *, interference_margin: bool = False) -> _ScheduleState | None:
        state = seed.clone()
        if interference_margin:
            passes = (
                (uplink_first, False),
                (uplink_first, True),
                (not uplink_first, False),
            )
            for ul_first, allow_new in passes:
                if not _fill_interleaved_slots(state, self.demands, self.rates, self.caps, self.caps,
                                               None, ul_first, interference_margin=True,
                                               allow_new_anchor=allow_new, deadline=deadline):
                    return None
        else:
            if not _fill_interleaved_slots(state, self.demands, self.rates, self.caps, self.caps,
                                           None, uplink_first, interference_margin=False,
                                           deadline=deadline):
                return None
        for b in range(state.B):
            if perf_counter() >= deadline:
                return None
            state.prune_unused_control(b)
        if interference_margin:
            if not _fill_interleaved_slots(state, self.demands, self.rates, self.caps, self.caps,
                                           None, uplink_first, interference_margin=True,
                                           allow_new_anchor=False, deadline=deadline):
                return None
        return state


def prepare_service_quota(sc: NTNScenario, ratio: float, seed: int) -> ServiceQuota:
    """Build one common-channel placement shared by both directional orders."""
    demands, rates, targets, reserve_caps = _service_quota_arrays(sc, ratio)
    initial = _common_channel_state(sc, np.random.default_rng(seed))
    return ServiceQuota(initial, demands, rates, targets,
                        np.column_stack((initial.dl_slots_cap, initial.ul_slots_cap)), reserve_caps)


def _replace_in_slot(st: _ScheduleState, quota: ServiceQuota, slot: int, direction: int,
                     dci_users: list[list[int]], adj_sets: list[set[int]],
                     act_w: np.ndarray, act_idx: np.ndarray, deadline: float) -> bool:
    if direction == 0:
        data, light, common, used = st.d_pdsch, st.x_dl, st.c_dl, st.d_cnt
        int_cnt, forbid, cnt_arr, m_cap = st.dl_int_cnt, st.forbid_dl, st.dl_cnt, st.cfg.m_dl
        weights, load_t, act_list = st.w_dl, st.dl_load[slot], st.dl_active[slot]
        lim, lim_tol = st.cfg.interference_limit_dl, st.lim_dl
        remove, unassign = st.remove_illum_dl, st.unset_pdsch
        anchor, place = _find_best_ack_slot, st.set_pdsch
    else:
        data, light, common, used = st.u_pusch, st.x_ul, st.c_ul, st.u_cnt
        int_cnt, forbid, cnt_arr, m_cap = st.ul_int_cnt, st.forbid_ul, st.ul_cnt, st.cfg.m_ul
        weights, load_t, act_list = st.w_ul, st.ul_load[slot], st.ul_active[slot]
        lim, lim_tol = st.cfg.interference_limit_ul, st.lim_ul
        remove, unassign = st.remove_illum_ul, st.unset_pusch
        anchor, place = _find_best_dci_slot, st.set_pusch

    delivered = np.minimum(quota.demands, np.column_stack((st.d_cnt, st.u_cnt)) * quota.rates)
    after_drop = np.minimum(quota.demands[:, direction], (used - 1) * quota.rates[:, direction])
    loss = delivered[:, direction] - after_drop
    surplus = delivered.sum(axis=1) - quota.targets
    gain = np.minimum(quota.rates[:, direction], quota.demands[:, direction] - delivered[:, direction])
    donors = np.flatnonzero((data[:, slot] == 1) & (surplus >= loss - 1e-7))
    if direction == 1:
        donors = donors[st.ack_load[donors, slot] == 0]
    # Only consider recipients not HD-FDD forbidden and blocked by at most one hard neighbor.
    recipients = np.flatnonzero(
        (light[:, slot] == 0) & (common[:, slot] == 0)
        & (forbid[:, slot] == 0) & (int_cnt[:, slot] <= 1) & (gain > 1e-7)
    )
    if not len(donors) or not len(recipients):
        return False
    if direction == 0:
        window = np.ix_(recipients, st.sc.w_ack[slot])
        anchor_exists = ((st.x_ul[window] == 1) & (st.ack_load[window] < st.c_ack)).any(axis=1)
    else:
        anchor_exists = (st.x_dl[np.ix_(recipients, st.sc.w_dci[slot])] == 1).any(axis=1)
    recipients = recipients[anchor_exists]
    if not len(recipients):
        return False

    if weights is not None and act_list:
        act_arr = np.asarray(act_list, dtype=np.intp)
        inv_slack = 1.0 / np.maximum(0.02, lim - load_t[act_arr])
        act_rel = inv_slack @ weights[np.ix_(act_arr, donors)]
        rec_rel = (weights[np.ix_(recipients, donors)] + weights[np.ix_(donors, recipients)].T).sum(axis=0)
        blocking = 0.5 * act_rel + rec_rel
    else:
        blocking = np.zeros(len(donors), dtype=np.float64)

    hard_recs = recipients[int_cnt[recipients, slot] == 1]
    if len(hard_recs):
        hard_set = set(hard_recs.tolist())
        for idx_d, d_beam in enumerate(donors.tolist()):
            blocking[idx_d] += 0.35 * len(adj_sets[d_beam] & hard_set)

    ranked_donors = donors[np.lexsort((donors, loss[donors], -blocking / np.maximum(loss[donors], 1e-7)))]
    beta = 5.0
    base = 0.005
    inv_lim = beta / max(1e-9, lim)
    attempts = 0
    for donor in ranked_donors.tolist():
        if perf_counter() >= deadline or attempts >= 4:
            break
        if direction == 0 and any(st.u_pusch[donor, s] and
                                  not any(t != slot and light[donor, t] for t in st.sc.w_dci[s])
                                  for s in dci_users[slot]):
            continue
        original_anchor = int(st.ack_owner[donor, slot]) if direction == 0 else anchor(st, donor, slot, allow_new=False)
        if original_anchor < 0:
            continue
        attempts += 1
        unassign(donor, slot)
        remove(donor, slot)

        cands = recipients[int_cnt[recipients, slot] == 0]
        if weights is not None and len(cands):
            cands = cands[load_t[cands] <= lim_tol]
        k = len(act_list)
        if weights is not None and k and len(cands):
            act_idx[:k] = act_list
            act_w[:k] = weights[act_idx[:k]]
            all_ok = (act_w[:k] <= (lim_tol - load_t[act_idx[:k]])[:, None]).all(axis=0)
            cands = cands[all_ok[cands]]

        added: list[int] = []
        added_gain = 0.0
        while len(cands) and cnt_arr[slot] < m_cap:
            if perf_counter() >= deadline:
                break
            if weights is not None and k:
                w_act = np.exp(inv_lim * load_t[act_idx[:k]])
                out_all = w_act @ act_w[:k]
                lc = load_t[cands]
                scores = gain[cands] / (base + out_all[cands] + lc * np.exp(inv_lim * lc))
            else:
                scores = gain[cands]
            pick = int(np.argmax(scores))
            recipient = int(cands[pick])
            partner = anchor(st, recipient, slot, allow_new=False)
            if partner >= 0:
                place(recipient, slot, partner)
                added.append(recipient)
                added_gain += float(gain[recipient])
                if weights is not None:
                    act_idx[k] = recipient
                    act_w[k] = weights[recipient]
                    k += 1
                keep = np.ones(len(cands), dtype=bool)
                keep[pick] = False
                keep &= int_cnt[cands, slot] == 0
                if weights is not None:
                    keep &= load_t[cands] <= lim_tol
                    all_ok = (act_w[:k] <= (lim_tol - load_t[act_idx[:k]])[:, None]).all(axis=0)
                    keep &= all_ok[cands]
                cands = cands[keep]
            else:
                cands = np.delete(cands, pick)

        if added and added_gain > float(loss[donor]) + 1e-7:
            st.prune_unused_control(donor)
            return True
        for recipient in reversed(added):
            unassign(recipient, slot)
            remove(recipient, slot)
        place(donor, slot, original_anchor)
    return False


def improve_service_slots(state: _ScheduleState, quota: ServiceQuota, deadline: float) -> tuple[_ScheduleState, int]:
    """Run multi-pass single-slot 1-for-k replacements with existing anchors and a service reserve."""
    st = state.clone()
    dci_users: list[list[int]] = [[] for _ in range(st.T)]
    for s, window in enumerate(st.sc.w_dci):
        for t in window:
            dci_users[t].append(s)
    adj_sets = [set(neighbors) for neighbors in st.adj]
    max_m = max(1, st.cfg.m_dl, st.cfg.m_ul)
    act_w = np.empty((max_m, st.B), dtype=np.float64)
    act_idx = np.empty(max_m, dtype=np.intp)

    changes = 0
    for _ in range(4):
        if perf_counter() >= deadline:
            break
        round_changes = 0
        # Examine slots with the highest occupied interference first.
        scores = []
        for d, (illumination, weights, load_mat, cap) in enumerate((
            (st.x_dl, st.w_dl, st.dl_load, st.cfg.m_dl),
            (st.x_ul, st.w_ul, st.ul_load, st.cfg.m_ul),
        )):
            if weights is None:
                occupancy = illumination.sum(axis=0) / max(1, cap)
            else:
                occupancy = np.max(load_mat.T * illumination, axis=0, initial=0)
            scores.extend((float(priority), t, d) for t, priority in enumerate(occupancy))
        for _, slot, direction in sorted(scores, reverse=True):
            if perf_counter() >= deadline:
                break
            for _ in range(3):
                if perf_counter() >= deadline:
                    break
                if _replace_in_slot(st, quota, slot, direction, dci_users, adj_sets, act_w, act_idx, deadline):
                    round_changes += 1
                    changes += 1
                else:
                    break
        if round_changes == 0:
            break
    if changes and perf_counter() < deadline:
        _fill_interleaved_slots(st, quota.demands, quota.rates, quota.caps, quota.caps,
                                None, False, interference_margin=True, allow_new_anchor=False,
                                deadline=deadline)
        for b in range(st.B):
            if perf_counter() >= deadline:
                break
            st.prune_unused_control(b)
    return st, changes
