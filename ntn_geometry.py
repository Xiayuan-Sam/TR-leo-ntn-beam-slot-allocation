"""
LEO Regenerative NTN Geometry & Physical Parameter Generator (3GPP TR 38.811 / 38.821).

Models an Earth-fixed hexagonal cluster of beams (each of radius R_b = 50 km)
served by a moving LEO satellite (default H = 600 km) at 120 kHz SCS (0.125 ms/slot).
Computes exact 3D spherical-Earth elevation angles, slant ranges, per-beam RTT
intervals, HD-FDD guard bands (with optional epoch drift envelope), satellite-view
angular / UV co-channel interference graphs, maximal cliques, unified K_offset,
valid K1/K2 sets, and elevation-dependent per-slot capacities.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral
from typing import Collection, List, Optional, Set, Tuple

import networkx as nx
import numpy as np

R_EARTH_KM = 6371.0
C_KM_PER_MS = 299.792458  # speed of light in km/ms
FAIRNESS_TIERS = (0.25, 0.50, 0.75)
FAIRNESS_LINES = tuple((len(FAIRNESS_TIERS) - i, sum(FAIRNESS_TIERS[:i])) for i in range(len(FAIRNESS_TIERS)))
INTERFERENCE_TOL = 1e-8


def fairness_credit(served: float, demand: float) -> float:
    if demand <= 0:
        return 0.0
    fraction = served / demand
    return sum(min(fraction, tier) for tier in FAIRNESS_TIERS)


@dataclass
class NTNConfig:
    """System-level physical and protocol parameters."""
    altitude_km: float = 600.0
    beam_radius_km: float = 50.0
    scs_khz: int = 120                 # mu = 3 -> T_slot = 0.125 ms
    t_sw_ms: float = 0.02              # HD-FDD Tx/Rx switching guard time (ms)
    t_proc1_ms: float = 0.25           # UE PDSCH -> PUCCH processing time (~2 slots at 120 kHz)
    t_proc2_ms: float = 0.25           # UE DCI -> PUSCH processing time (~2 slots at 120 kHz)
    theta_min_deg: float = 30.0        # Minimum service elevation angle of cell/coverage
    num_rings_hex: int = 2             # Hex rings around region center: 1->7 beams, 2->19 beams, 3->37 beams
    cycle_slots: int = 160             # BHTP cycle length T (160 slots = 20 ms at 120 kHz)
    m_dl: int = 4                      # Max simultaneously active DL beams per slot
    m_ul: int = 4                      # Max simultaneously active UL beams per slot
    gamma_min_deg: float = 8.5         # Min satellite-view angular separation for co-channel beams
    freq_reuse_colors: int = 1         # 1 = full frequency reuse; 3 or 4 = multi-color
    k1_candidates: Tuple[int, ...] = (2, 4, 6, 8, 12, 16, 20, 24)
    k2_candidates: Tuple[int, ...] = (2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32)
    c_ack: Optional[int] = 8           # Max HARQ-ACKs per UL slot; None => unlimited (compact mode)
    n_dl_com: int = 1                  # SSB/SIB slots per beam per cycle
    n_ul_com: int = 1                  # PRACH slots per beam per cycle
    epoch_duration_s: float = 1.0      # T_ep for drift-envelope guard band (s)
    lambda_energy: float = 1e-3        # Small penalty on illuminated slots to save power
    cyclic: bool = True                # Modulo-T cyclic BHTP scheduling
    paired_common_channels: bool = True
    ssb_window_ms: float = 5.0          # Shared window starting at slot zero
    prach_processing_ms: float = 0.25   # Modelled SSB-to-PRACH preparation time
    interference_limit_dl: float = 0.25 # Max co-channel interference / desired signal
    interference_limit_ul: float = 0.25
    interference_reference_leakage: float = 0.16  # Relative leakage at gamma_min_deg
    fairness_weight: float = 0.25       # Share of normalized utility assigned to fairness

    @property
    def mu(self) -> int:
        return int(round(math.log2(self.scs_khz / 15)))

    @property
    def t_slot_ms(self) -> float:
        return 1.0 / (2 ** self.mu)

    @property
    def orbital_velocity_km_s(self) -> float:
        mu_earth = 398600.4418  # km^3/s^2
        return math.sqrt(mu_earth / (R_EARTH_KM + self.altitude_km))


@dataclass
class BeamInfo:
    """Per-beam geometric and timing properties at a given epoch."""
    beam_id: int
    ring_idx: int               # Hex ring index in ground cluster (0 = center)
    color: int                  # Frequency reuse color
    ecef_km: np.ndarray         # Ground beam center in ECEF (km)
    elev_deg: float             # Center elevation angle (deg)
    azim_deg: float             # Satellite-centric azimuth (deg)
    off_nadir_deg: float        # Off-nadir angle alpha_b (deg)
    slant_range_km: float       # Center slant range d_c (km)
    uv: Tuple[float, float]     # Planar array UV direction cosines
    rtt_min_ms: float           # Min RTT across beam (and epoch drift)
    rtt_max_ms: float           # Max RTT across beam (and epoch drift)
    delta_low: int              # Guard band lower bound (slots)
    delta_high: int             # Guard band upper bound (slots)
    guard_band: Set[int]        # Forbidden (s - t) offsets (slots)
    rate_dl_mbps_slot: float    # Effective DL payload per PDSCH slot (kbits/slot)
    rate_ul_mbps_slot: float    # Effective UL payload per PUSCH slot (kbits/slot)
    demand_dl_kbits: float      # DL demand in cycle T (kbits)
    demand_ul_kbits: float      # UL demand in cycle T (kbits)
    weight_dl: float = 1.0
    weight_ul: float = 1.0


@dataclass
class NTNScenario:
    """Complete optimization input for a single scheduling epoch."""
    config: NTNConfig
    epoch_id: int
    sat_time_s: float
    sat_ecef_km: np.ndarray
    beams: List[BeamInfo]
    k_offset_15khz: int
    k_offset_slots: int
    valid_k1: List[int]
    valid_k2: List[int]
    w_dci: List[List[int]]          # w_dci[s] = list of valid DL slots t for UL slot s
    w_ack: List[List[int]]          # w_ack[t] = list of valid UL slots s for DL slot t
    interference_edges: List[Tuple[int, int]]
    cliques: List[List[int]]        # Maximal cliques of interference graph
    interference_dl: Optional[np.ndarray] = None  # [victim, interferer]
    interference_ul: Optional[np.ndarray] = None

    @property
    def ssb_window_slots(self) -> int:
        if not self.config.paired_common_channels:
            return self.num_slots
        return min(self.num_slots, math.floor(self.config.ssb_window_ms / self.config.t_slot_ms))

    def prach_delay_slots(self, b: int) -> int:
        cfg = self.config
        return 1 + math.ceil((self.beams[b].rtt_max_ms + max(cfg.t_sw_ms, cfg.prach_processing_ms)) / cfg.t_slot_ms)

    def prach_ssb_candidates(self, b: int, s: int) -> range:
        return range(max(0, min(self.ssb_window_slots, s - self.prach_delay_slots(b) + 1)))

    @property
    def fairness_bonus(self) -> float:
        """Coefficient of each capped normalized satisfaction term, in weighted kbit."""
        weighted_demand = sum(b.weight_dl * b.demand_dl_kbits + b.weight_ul * b.demand_ul_kbits for b in self.beams)
        active = sum(demand > 0 for b in self.beams for demand in (b.demand_dl_kbits, b.demand_ul_kbits))
        weight = self.config.fairness_weight
        return weighted_demand * weight / ((1 - weight) * active * sum(FAIRNESS_TIERS)) if active else 0.0

    @property
    def num_beams(self) -> int:
        return len(self.beams)

    @property
    def num_slots(self) -> int:
        return self.config.cycle_slots


def slant_range_from_psi(psi_rad: float, altitude_km: float) -> float:
    """Exact spherical-Earth slant range given geocentric angle psi (rad)."""
    r_sat = R_EARTH_KM + altitude_km
    return math.sqrt(R_EARTH_KM ** 2 + r_sat ** 2 - 2.0 * R_EARTH_KM * r_sat * math.cos(psi_rad))


def psi_from_elevation(elev_deg: float, altitude_km: float) -> float:
    """Exact geocentric angle psi (rad) from elevation angle (deg)."""
    th = math.radians(elev_deg)
    ratio = min(1.0, (R_EARTH_KM / (R_EARTH_KM + altitude_km)) * math.cos(th))
    return math.acos(ratio) - th


def max_rtt_at_min_elevation(cfg: NTNConfig) -> float:
    """Worst-case RTT (ms) at far edge of a beam centered at theta_min."""
    psi_edge = psi_from_elevation(cfg.theta_min_deg, cfg.altitude_km) + cfg.beam_radius_km / R_EARTH_KM
    return 2.0 * slant_range_from_psi(psi_edge, cfg.altitude_km) / C_KM_PER_MS


def generate_hex_ground_beams(
    num_rings: int,
    beam_radius_km: float,
    freq_reuse_colors: int = 1,
) -> List[Tuple[int, int, int, np.ndarray]]:
    """
    Generate Earth-fixed hexagonal beam centers projected onto the sphere around
    reference point (0, 0, R_EARTH_KM).

    Returns list of (beam_id, hex_ring, color, ecef_km).
    Center-to-center spacing between adjacent hexagons = sqrt(3) * R_b.
    """
    spacing = math.sqrt(3.0) * beam_radius_km
    # Axial hex coordinates (q, r)
    coords: List[Tuple[int, int, int]] = []
    for q in range(-num_rings, num_rings + 1):
        for r in range(-num_rings, num_rings + 1):
            s = -q - r
            ring = max(abs(q), abs(r), abs(s))
            if ring <= num_rings:
                coords.append((ring, q, r))
    # Sort nicely by ring then angle
    coords.sort(key=lambda item: (item[0], math.atan2(math.sqrt(3.0) * (item[2] + item[1] / 2.0), 1.5 * item[1])))

    beams = []
    for bid, (ring, q, r) in enumerate(coords):
        # Local tangent plane (x, y) in km
        x_km = spacing * (q + 0.5 * r)
        y_km = spacing * (math.sqrt(3.0) / 2.0 * r)
        arc_km = math.hypot(x_km, y_km)
        psi = arc_km / R_EARTH_KM
        if arc_km < 1e-9:
            ecef = np.array([0.0, 0.0, R_EARTH_KM])
        else:
            ux, uy = x_km / arc_km, y_km / arc_km
            ecef = np.array([
                R_EARTH_KM * math.sin(psi) * ux,
                R_EARTH_KM * math.sin(psi) * uy,
                R_EARTH_KM * math.cos(psi),
            ])
        if freq_reuse_colors == 3:
            color = (q - r) % 3
        elif freq_reuse_colors == 4:
            color = ((q % 2) * 2) + (r % 2)
        else:
            color = 0
        beams.append((bid, ring, color, ecef))
    return beams


def satellite_ecef_at_time(
    time_s: float,
    cfg: NTNConfig,
    pass_offset_y_km: float = 150.0,
) -> np.ndarray:
    """
    Circular LEO orbit passing over the ground service area around t = 0.
    Moves along +x in an orbital plane shifted cross-track by pass_offset_y_km.
    """
    r_sat = R_EARTH_KM + cfg.altitude_km
    omega = cfg.orbital_velocity_km_s / r_sat  # rad/s
    phi_along = omega * time_s
    phi_cross = pass_offset_y_km / R_EARTH_KM
    # Rotate (0, 0, r_sat) by cross-track tilt around x, then along-track around y
    x = r_sat * math.sin(phi_along) * math.cos(phi_cross)
    y = r_sat * math.sin(phi_cross)
    z = r_sat * math.cos(phi_along) * math.cos(phi_cross)
    return np.array([x, y, z])


def _rtt_at_psi(psi: float, cfg: NTNConfig) -> Tuple[float, float]:
    radius = cfg.beam_radius_km / R_EARTH_KM
    return (
        2.0 * slant_range_from_psi(max(0.0, psi - radius), cfg.altitude_km) / C_KM_PER_MS,
        2.0 * slant_range_from_psi(min(math.pi, psi + radius), cfg.altitude_km) / C_KM_PER_MS,
    )


def _epoch_psi_extrema(
    ecef: np.ndarray, start_s: float, cfg: NTNConfig, pass_offset_y_km: float,
) -> Tuple[float, float]:
    """Evaluate endpoints and stationary points of the satellite/beam dot product."""
    omega = cfg.orbital_velocity_km_s / (R_EARTH_KM + cfg.altitude_km)
    start = omega * start_s
    end = omega * (start_s + cfg.epoch_duration_s)
    x, y, z = ecef / np.linalg.norm(ecef)
    phi_cross = pass_offset_y_km / R_EARTH_KM
    scale = math.cos(phi_cross)
    center = math.atan2(x * scale, z * scale)

    def cos_psi(phi: float) -> float:
        return scale * (x * math.sin(phi) + z * math.cos(phi)) + y * math.sin(phi_cross)

    values = [cos_psi(start), cos_psi(end)]
    if (center - start) % math.tau <= end - start:
        values.append(cos_psi(center))
    if (center + math.pi - start) % math.tau <= end - start:
        values.append(cos_psi(center + math.pi))
    return (math.acos(float(np.clip(max(values), -1.0, 1.0))),
            math.acos(float(np.clip(min(values), -1.0, 1.0))))


def _beam_geometry_at_sat(
    beam_ecef: np.ndarray,
    sat_ecef: np.ndarray,
    cfg: NTNConfig,
) -> Tuple[float, float, float, float, Tuple[float, float], float, float]:
    """Compute (elev_deg, azim_deg, off_nadir_deg, slant_km, uv, rtt_min_ms, rtt_max_ms)."""
    # Geocentric angle between sub-satellite point and beam center
    cos_psi = float(np.clip(
        np.dot(beam_ecef, sat_ecef) / (np.linalg.norm(beam_ecef) * np.linalg.norm(sat_ecef)),
        -1.0, 1.0,
    ))
    psi = math.acos(cos_psi)
    d_c = slant_range_from_psi(psi, cfg.altitude_km)

    # Exact elevation angle at ground center:
    # vector from ground to sat projected onto local zenith (beam_ecef / R_E)
    los = sat_ecef - beam_ecef
    zenith = beam_ecef / np.linalg.norm(beam_ecef)
    sin_elev = float(np.clip(np.dot(los, zenith) / np.linalg.norm(los), -1.0, 1.0))
    elev_deg = math.degrees(math.asin(sin_elev))

    # Satellite-local nadir frame (+z_sat points toward Earth center)
    z_sat = -sat_ecef / np.linalg.norm(sat_ecef)
    ref = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(ref, z_sat)) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    x_sat = ref - np.dot(ref, z_sat) * z_sat
    x_sat /= np.linalg.norm(x_sat)
    y_sat = np.cross(z_sat, x_sat)

    e_b = (beam_ecef - sat_ecef) / np.linalg.norm(beam_ecef - sat_ecef)
    u = float(np.dot(e_b, x_sat))
    v = float(np.dot(e_b, y_sat))
    w = float(np.clip(np.dot(e_b, z_sat), -1.0, 1.0))
    off_nadir_deg = math.degrees(math.acos(w))
    azim_deg = math.degrees(math.atan2(v, u)) % 360.0

    rtt_min_ms, rtt_max_ms = _rtt_at_psi(psi, cfg)
    return elev_deg, azim_deg, off_nadir_deg, d_c, (u, v), rtt_min_ms, rtt_max_ms


def _slot_rate_kbits(slant_km: float, off_nadir_deg: float, is_dl: bool, t_slot_ms: float) -> float:
    """
    Elevation- and scan-loss-aware per-slot achievable payload (kbits/slot).
    Uses a clean Shannon-inspired Ka-band link-budget scaling normalized around nadir.
    """
    d_ref = 600.0
    # Path loss + planar array scan loss (~cos^1.2(alpha))
    scan_factor = max(0.25, math.cos(math.radians(off_nadir_deg)) ** 1.2)
    snr_nadir = 18.0 if is_dl else 10.0  # linear SNR at nadir (12.5 dB DL / 10 dB UL)
    snr_lin = snr_nadir * (d_ref / slant_km) ** 2 * scan_factor
    se = math.log2(1.0 + snr_lin)  # bps/Hz
    # Assume 100 MHz effective channel bandwidth.
    bw_mhz = 100.0
    eff = 0.80 if is_dl else 0.72
    # MHz * ms * bps/Hz = kbits
    return bw_mhz * t_slot_ms * eff * se


def build_ntn_scenario(
    cfg: NTNConfig,
    sat_time_s: float = -45.0,
    epoch_id: int = 0,
    pass_offset_y_km: float = 180.0,
    seed: int = 42,
    demand_scale_dl: float = 1.0,
    demand_scale_ul: float = 0.65,
    custom_demands: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    custom_interference: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    *,
    allow_partial_coverage: bool = False,
    beam_ids: Collection[int] | None = None,
    whole_beam_coverage: bool = False,
) -> NTNScenario:
    """
    Construct an NTNScenario at satellite pass time `sat_time_s`, including
    drift-envelope guard bands over [sat_time_s, sat_time_s + cfg.epoch_duration_s].
    With partial coverage, omit beam positions below the service elevation
    anywhere in the epoch and retain the fixed grid IDs for the remaining beams.
    Optionally restrict the fixed grid IDs and require coverage to the beam edge.
    Demand vectors and supplied interference matrices always index the full grid.
    """
    rng = np.random.default_rng(seed)
    raw_beams = generate_hex_ground_beams(
        num_rings=cfg.num_rings_hex,
        beam_radius_km=cfg.beam_radius_km,
        freq_reuse_colors=cfg.freq_reuse_colors,
    )
    selected_ids = None if beam_ids is None else set(beam_ids)
    if selected_ids is not None and any(b < 0 or b >= len(raw_beams) for b in selected_ids):
        raise ValueError("Beam IDs must belong to the full hexagonal grid.")

    if cfg.epoch_duration_s < 0:
        raise ValueError("Epoch duration must be nonnegative.")
    if cfg.c_ack is not None and (not isinstance(cfg.c_ack, Integral) or cfg.c_ack < 0):
        raise ValueError("HARQ-ACK capacity must be a nonnegative integer or None.")
    if cfg.paired_common_channels and (cfg.n_dl_com, cfg.n_ul_com) not in ((1, 1), (0, 0)):
        raise ValueError("Paired common channels require one SSB and one PRACH per beam (or both disabled).")
    if cfg.paired_common_channels and not 0 < cfg.ssb_window_ms <= 5.0:
        raise ValueError("The shared SSB window must be in (0, 5] ms.")
    if not math.isfinite(cfg.prach_processing_ms) or cfg.prach_processing_ms < 0:
        raise ValueError("PRACH processing time must be finite and nonnegative.")
    if not 0 <= cfg.fairness_weight < 1:
        raise ValueError("Fairness weight must be in [0, 1).")
    for value in (cfg.interference_limit_dl, cfg.interference_limit_ul, cfg.interference_reference_leakage):
        if not math.isfinite(value) or value < 0:
            raise ValueError("Interference limits and reference leakage must be finite and nonnegative.")
    sat_mid = satellite_ecef_at_time(sat_time_s + 0.5 * cfg.epoch_duration_s, cfg, pass_offset_y_km)

    # Unified cell-wide K_offset determined by theta_min (3GPP SIB19)
    rtt_max_cell_ms = max_rtt_at_min_elevation(cfg)
    k_offset_15khz = math.ceil(rtt_max_cell_ms / 1.0)
    k_offset_slots = (2 ** cfg.mu) * k_offset_15khz

    min_k1_total = math.ceil((rtt_max_cell_ms + max(cfg.t_proc1_ms, cfg.t_sw_ms)) / cfg.t_slot_ms) + 1
    min_k2_total = math.ceil((rtt_max_cell_ms + max(cfg.t_proc2_ms, cfg.t_sw_ms)) / cfg.t_slot_ms) + 1
    valid_k1 = [k for k in cfg.k1_candidates if k_offset_slots + k >= min_k1_total]
    valid_k2 = [k for k in cfg.k2_candidates if k_offset_slots + k >= min_k2_total]
    if not valid_k1 or not valid_k2:
        raise ValueError("No valid K1 or K2 candidates satisfy processing time at theta_min.")

    T = cfg.cycle_slots
    if cfg.cyclic and T <= k_offset_slots + max(max(valid_k1), max(valid_k2)):
        raise ValueError(
            f"Cycle length T={T} must exceed K_offset+max(K1,K2)={k_offset_slots + max(max(valid_k1), max(valid_k2))}."
        )

    # Precompute unified DCI and ACK windows
    w_dci: List[List[int]] = []
    for s in range(T):
        if cfg.cyclic:
            ts = sorted({(s - k_offset_slots - k2) % T for k2 in valid_k2})
        else:
            ts = sorted({s - k_offset_slots - k2 for k2 in valid_k2 if 0 <= s - k_offset_slots - k2 < T})
        w_dci.append(ts)

    w_ack: List[List[int]] = []
    for t in range(T):
        if cfg.cyclic:
            ss = sorted({(t + k_offset_slots + k1) % T for k1 in valid_k1})
        else:
            ss = sorted({t + k_offset_slots + k1 for k1 in valid_k1 if 0 <= t + k_offset_slots + k1 < T})
        w_ack.append(ss)

    # Build per-beam info
    beams: List[BeamInfo] = []
    num_b = len(raw_beams)
    # Realistic heterogeneous demand (hotspot beams + regular beams)
    hotspot_factors = rng.uniform(0.6, 1.5, size=num_b)
    if num_b >= 7:
        hotspot_factors[0] = 1.8
        hotspot_factors[2] = 1.6

    psi_limit = psi_from_elevation(cfg.theta_min_deg, cfg.altitude_km)
    if whole_beam_coverage:
        psi_limit -= cfg.beam_radius_km / R_EARTH_KM
    for bid, ring, color, ecef in raw_beams:
        if selected_ids is not None and bid not in selected_ids:
            continue
        psi_min, psi_max = _epoch_psi_extrema(ecef, sat_time_s, cfg, pass_offset_y_km)
        if psi_max > psi_limit + 1e-12:
            if allow_partial_coverage:
                continue
            raise ValueError(f"Beam {bid} drops below the minimum service elevation "
                             f"({cfg.theta_min_deg:g}°) during the epoch.")
        elev_mid, azim_mid, alpha_mid, d_mid, uv_mid, _, _ = _beam_geometry_at_sat(ecef, sat_mid, cfg)
        rtt_min_env, _ = _rtt_at_psi(psi_min, cfg)
        _, rtt_max_env = _rtt_at_psi(psi_max, cfg)

        d_low = math.floor((rtt_min_env - cfg.t_sw_ms) / cfg.t_slot_ms)
        d_high = math.ceil((rtt_max_env + cfg.t_sw_ms) / cfg.t_slot_ms)
        guard_set = set(range(d_low, d_high + 1))

        rate_dl = _slot_rate_kbits(d_mid, alpha_mid, True, cfg.t_slot_ms)
        rate_ul = _slot_rate_kbits(d_mid, alpha_mid, False, cfg.t_slot_ms)

        if custom_demands is not None:
            dem_dl = float(custom_demands[0][bid])
            dem_ul = float(custom_demands[1][bid])
        else:
            # Target average load scaled relative to total available satellite slots
            grid_size = num_b if selected_ids is None else len(selected_ids)
            avg_slots_per_beam = (cfg.m_dl * T) / max(1, grid_size)
            dem_dl = rate_dl * avg_slots_per_beam * 0.95 * demand_scale_dl * hotspot_factors[bid]
            dem_ul = rate_ul * avg_slots_per_beam * 0.95 * demand_scale_ul * hotspot_factors[bid]

        if not all(math.isfinite(d) and d >= 0 for d in (dem_dl, dem_ul)):
            raise ValueError("Traffic demands must be finite and nonnegative.")

        beams.append(BeamInfo(
            beam_id=bid,
            ring_idx=ring,
            color=color,
            ecef_km=ecef,
            elev_deg=elev_mid,
            azim_deg=azim_mid,
            off_nadir_deg=alpha_mid,
            slant_range_km=d_mid,
            uv=uv_mid,
            rtt_min_ms=rtt_min_env,
            rtt_max_ms=rtt_max_env,
            delta_low=d_low,
            delta_high=d_high,
            guard_band=guard_set,
            rate_dl_mbps_slot=rate_dl,
            rate_ul_mbps_slot=rate_ul,
            demand_dl_kbits=dem_dl,
            demand_ul_kbits=dem_ul,
        ))

    # Each LOS direction rotates at most v / minimum slant range, in rad/s.
    # Test the midpoint of each interval, subdividing if that bound cannot rule out a conflict.
    angular_rate = 2 * cfg.orbital_velocity_km_s / cfg.altitude_km
    threshold = math.radians(cfg.gamma_min_deg)
    positions = {sat_time_s + 0.5 * cfg.epoch_duration_s: sat_mid}

    def angle_at(i: int, j: int, time_s: float) -> float:
        if time_s not in positions:
            positions[time_s] = satellite_ecef_at_time(time_s, cfg, pass_offset_y_km)
        ei = beams[i].ecef_km - positions[time_s]
        ej = beams[j].ecef_km - positions[time_s]
        cos_g = float(np.clip(np.dot(ei, ej) / (np.linalg.norm(ei) * np.linalg.norm(ej)), -1, 1))
        return math.acos(cos_g)

    def interferes(i: int, j: int) -> bool:
        if threshold <= 0:
            return False
        intervals = [(sat_time_s, sat_time_s + cfg.epoch_duration_s)]
        while intervals:
            start, end = intervals.pop()
            mid = 0.5 * (start + end)
            angle = angle_at(i, j, mid)
            if angle - angular_rate * (end - start) / 2 >= threshold:
                continue
            if angle < threshold or end - start <= 0.01:
                return True
            intervals.extend(((start, mid), (mid, end)))
        return False

    G = nx.Graph()
    active_count = len(beams)
    G.add_nodes_from(range(active_count))
    ground = np.asarray([b.ecef_km for b in beams]).reshape(-1, 3)
    colors = np.asarray([b.color for b in beams])
    cochannel = np.triu(colors[:, None] == colors, k=1)

    def pair_angles(position: np.ndarray) -> np.ndarray:
        directions = ground - position
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        return np.arccos(np.clip(directions @ directions.T, -1, 1))

    mid_angles = pair_angles(sat_mid)
    screened = cochannel & (mid_angles - angular_rate * cfg.epoch_duration_s / 2 < threshold)
    edges = [(int(i), int(j)) for i, j in zip(*np.nonzero(screened)) if interferes(i, j)]
    G.add_edges_from(edges)
    leakage = np.zeros((active_count, active_count))
    if custom_interference is None and cfg.interference_reference_leakage and active_count:
        lower = mid_angles
        for fraction in (0, 0.25, 0.75, 1):
            position = satellite_ecef_at_time(sat_time_s + fraction * cfg.epoch_duration_s, cfg, pass_offset_y_km)
            lower = np.minimum(lower, pair_angles(position))
        lower -= angular_rate * cfg.epoch_duration_s / 8
        reference = threshold or math.radians(8.5)
        leakage = np.where(cochannel, cfg.interference_reference_leakage * (reference / np.maximum(lower, reference)) ** 2, 0)
        for i, j in edges:
            leakage[i, j] = 0.0
        leakage += leakage.T

    if custom_interference is not None:
        interference_dl, interference_ul = (np.array(values, dtype=float, copy=True) for values in custom_interference)
        for values in (interference_dl, interference_ul):
            if (values.shape != (num_b, num_b) or not np.all(np.isfinite(values))
                    or np.any(values < 0) or np.any(np.diag(values))):
                raise ValueError("Interference matrices must be finite, nonnegative B-by-B arrays with zero diagonals.")
        active_indices = np.ix_([beam.beam_id for beam in beams], [beam.beam_id for beam in beams])
        interference_dl = interference_dl[active_indices]
        interference_ul = interference_ul[active_indices]
    else:
        interference_dl = leakage
        weakest_signal = np.array([b.rtt_max_ms for b in beams])
        strongest_interferer = np.array([b.rtt_min_ms for b in beams])
        interference_ul = leakage * (weakest_signal[:, None] / strongest_interferer[None, :]) ** 2

    cliques = [sorted(c) for c in nx.find_cliques(G) if len(c) >= 2]

    return NTNScenario(
        config=cfg,
        epoch_id=epoch_id,
        sat_time_s=sat_time_s,
        sat_ecef_km=sat_mid,
        beams=beams,
        k_offset_15khz=k_offset_15khz,
        k_offset_slots=k_offset_slots,
        valid_k1=valid_k1,
        valid_k2=valid_k2,
        w_dci=w_dci,
        w_ack=w_ack,
        interference_edges=edges,
        cliques=cliques,
        interference_dl=interference_dl,
        interference_ul=interference_ul,
    )


def summarize_scenario(sc: NTNScenario) -> str:
    elevs = [b.elev_deg for b in sc.beams]
    g_widths = [len(b.guard_band) for b in sc.beams]
    lines = [
        f"=== NTN Scenario (Epoch {sc.epoch_id}, t={sc.sat_time_s:+.1f}s) ===",
        f"Beams: {sc.num_beams}, Slots T: {sc.num_slots} ({sc.num_slots*sc.config.t_slot_ms:.1f} ms), "
        f"M_DL={sc.config.m_dl}, M_UL={sc.config.m_ul}, T_ep={sc.config.epoch_duration_s}s",
        f"Elevation range: [{min(elevs):.1f} deg, {max(elevs):.1f} deg]",
        f"Guard band width range: [{min(g_widths)}, {max(g_widths)}] slots",
        f"Unified K_offset: {sc.k_offset_15khz} ms ({sc.k_offset_slots} slots @ {sc.config.scs_khz} kHz)",
        f"Valid K1 ({len(sc.valid_k1)}): {sc.valid_k1} | Valid K2 ({len(sc.valid_k2)}): {sc.valid_k2[:6]}...",
        f"Interference edges: {len(sc.interference_edges)}, Maximal cliques: {len(sc.cliques)}",
        f"Aggregate interference limits (DL/UL): {sc.config.interference_limit_dl:g}/{sc.config.interference_limit_ul:g}; "
        f"Fairness weight: {sc.config.fairness_weight:g}",
    ]
    if sc.config.paired_common_channels and sc.config.n_dl_com:
        lines.append(f"Shared SSB window: {sc.ssb_window_slots} slots, one forward SSB/PRACH pair per beam")
    return "\n".join(lines)
