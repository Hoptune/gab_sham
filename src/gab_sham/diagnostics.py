"""Post-inference galaxy-halo diagnostics reproducing Sec. 6 of arXiv:2211.11745 & arXiv:2305.09637.

Implements:
- Croton, Gao & White (2007) halo-mass-binned galaxy shuffling for galaxy assembly bias (xi / xi_shuf)
- Halo Occupation Distribution (HOD) measurement <N_cen(M)>, <N_sat(M)>, <N_tot(M)>
- Cumulative Halo Mass Function abundance-matching mass alignment (for comparing Planck vs Low S8
  or TNG300 vs TNG300-mimic HODs)
- Zheng et al. (2005) 5-parameter HOD fitting (arXiv:2305.09637 Eqs. 14-16 & Table 2)
- V_max completeness diagnostic (arXiv:2305.09637 Fig. 2)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import curve_fit
from scipy.special import erf

from .catalog import SubhaloCatalog
from .observables import compute_xi_r
from .shame import GalaxyCatalog


def _extract_unique_halos(subhalo_cat: SubhaloCatalog) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract unique host halo IDs, central positions, and host masses from a SubhaloCatalog."""
    cen = subhalo_cat.is_central
    if np.any(cen):
        return (
            subhalo_cat.halo_id[cen].copy(),
            subhalo_cat.pos[cen].copy(),
            subhalo_cat.host_mass[cen].copy(),
        )
    # Fallback if no central flags present: take first occurrence of each halo_id
    uniq_ids, first_idx = np.unique(subhalo_cat.halo_id, return_index=True)
    return uniq_ids, subhalo_cat.pos[first_idx].copy(), subhalo_cat.host_mass[first_idx].copy()


def shuffle_galaxies_croton2007(
    gal_cat: GalaxyCatalog,
    subhalo_cat: SubhaloCatalog,
    dlog_mass: float = 0.1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Shuffle galaxy populations among host halos of similar mass (Croton, Gao & White 2007).

    In bins of `dlog_mass` dex (default 0.1 dex as in arXiv:2211.11745 Sec. 6.2 & arXiv:2305.09637 Sec. 6.1),
    randomly permutes all host halos (occupied and unoccupied) and moves each halo's entire
    galaxy population to its paired halo while preserving exact relative satellite positions
    Delta x = wrap(x_gal - x_host).

    Strictly preserves:
    - Exact Halo Occupation Distribution <N(M_h)>
    - Exact 1-halo pair separations and 1-halo clustering amplitude

    Returns
    -------
    shuffled_pos : ndarray of shape (N_gal, 3)
        Shuffled periodic galaxy positions in [0, box_size).
    """
    if rng is None:
        rng = np.random.default_rng()

    box_size = gal_cat.box_size
    halo_ids, halo_pos, halo_mass = _extract_unique_halos(subhalo_cat)
    n_halos = len(halo_ids)
    log_m = np.log10(np.maximum(halo_mass, 1.0))

    # Map halo_id -> index in [0, n_halos)
    order_hid = np.argsort(halo_ids)
    sorted_hid = halo_ids[order_hid]
    sorted_pos = halo_pos[order_hid]
    sorted_log_m = log_m[order_hid]

    # Build permutation of host halos within 0.1 dex mass bins
    m_min, m_max = float(np.min(sorted_log_m)), float(np.max(sorted_log_m))
    n_bins = max(1, int(np.ceil((m_max - m_min) / dlog_mass)))
    edges = np.linspace(m_min, m_max + 1e-9, n_bins + 1)
    bin_ids = np.clip(np.digitize(sorted_log_m, edges) - 1, 0, n_bins - 1)

    perm_map = np.arange(n_halos, dtype=np.int64)
    for b in range(n_bins):
        idx_b = np.where(bin_ids == b)[0]
        if len(idx_b) > 1:
            perm_map[idx_b] = rng.permutation(idx_b)

    # Locate each galaxy's original host halo in sorted_hid
    gal_h_idx = np.searchsorted(sorted_hid, gal_cat.halo_id)
    if np.any(gal_h_idx >= n_halos) or np.any(sorted_hid[gal_h_idx] != gal_cat.halo_id):
        raise ValueError("Some galaxy halo_ids were not found among host halos in subhalo_cat.")

    orig_host_pos = sorted_pos[gal_h_idx]
    new_host_pos = sorted_pos[perm_map[gal_h_idx]]

    # Exact minimum-image relative offset preserved during transplantation
    rel = gal_cat.pos - orig_host_pos
    rel -= box_size * np.round(rel / box_size)
    return np.mod(new_host_pos + rel, box_size)


def measure_galaxy_assembly_bias(
    gal_cat: GalaxyCatalog,
    subhalo_cat: SubhaloCatalog,
    r_bins: np.ndarray,
    n_shuffles: int = 5,
    dlog_mass: float = 0.1,
    nthreads: int = 1,
    backend: str = "auto",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Measure galaxy assembly bias ratio xi_orig(r) / xi_shuf(r) via Croton+2007 shuffling.

    Returns
    -------
    r_centers : ndarray
        Geometric radial bin centers.
    gab_ratio : ndarray
        xi_orig(r) / <xi_shuf(r)> (equals b_GAB^2 on linear scales).
    xi_orig : ndarray
        Real-space correlation function of the original catalog.
    xi_shuf_mean : ndarray
        Mean real-space correlation function across `n_shuffles` shuffled realizations.
    """
    r_centers, xi_orig = compute_xi_r(
        gal_cat.pos, box_size=gal_cat.box_size, r_bins=r_bins, nthreads=nthreads, backend=backend
    )
    rng = np.random.default_rng(seed)
    xi_shuf_acc = np.zeros_like(xi_orig)
    for _ in range(n_shuffles):
        shuf_pos = shuffle_galaxies_croton2007(gal_cat, subhalo_cat, dlog_mass=dlog_mass, rng=rng)
        _, xi_s = compute_xi_r(
            shuf_pos, box_size=gal_cat.box_size, r_bins=r_bins, nthreads=nthreads, backend=backend
        )
        xi_shuf_acc += xi_s

    xi_shuf_mean = xi_shuf_acc / float(n_shuffles)
    with np.errstate(divide="ignore", invalid="ignore"):
        gab_ratio = np.where(np.abs(xi_shuf_mean) > 1e-12, xi_orig / xi_shuf_mean, np.nan)
    return r_centers, gab_ratio, xi_orig, xi_shuf_mean


@dataclass
class HODMeasurement:
    """Binned Halo Occupation Distribution <N(M_h)>."""

    log_m_centers: np.ndarray
    n_halos: np.ndarray
    n_cen: np.ndarray
    n_sat: np.ndarray
    n_tot: np.ndarray


def measure_hod(
    gal_cat: GalaxyCatalog,
    subhalo_cat: SubhaloCatalog,
    log_m_bins: np.ndarray,
    aligned_halo_masses: np.ndarray | None = None,
) -> HODMeasurement:
    """Measure mean central, satellite, and total halo occupation vs. log10(M_host)."""
    halo_ids, _, halo_mass = _extract_unique_halos(subhalo_cat)
    masses_use = halo_mass if aligned_halo_masses is None else np.asarray(aligned_halo_masses, dtype=np.float64)
    if len(masses_use) != len(halo_ids):
        raise ValueError("aligned_halo_masses length must match unique host halo count.")

    log_m_halos = np.log10(np.maximum(masses_use, 1.0))
    order = np.argsort(halo_ids)
    sorted_hid = halo_ids[order]
    sorted_log_m = log_m_halos[order]

    gal_h_idx = np.searchsorted(sorted_hid, gal_cat.halo_id)
    gal_log_m = sorted_log_m[gal_h_idx]

    n_halos, _ = np.histogram(sorted_log_m, bins=log_m_bins)
    n_cen_counts, _ = np.histogram(gal_log_m[gal_cat.is_central], bins=log_m_bins)
    n_sat_counts, _ = np.histogram(gal_log_m[~gal_cat.is_central], bins=log_m_bins)

    with np.errstate(divide="ignore", invalid="ignore"):
        n_cen = np.where(n_halos > 0, n_cen_counts / n_halos, np.nan)
        n_sat = np.where(n_halos > 0, n_sat_counts / n_halos, np.nan)
        n_tot = np.where(n_halos > 0, (n_cen_counts + n_sat_counts) / n_halos, np.nan)

    centers = 0.5 * (log_m_bins[:-1] + log_m_bins[1:])
    return HODMeasurement(
        log_m_centers=centers,
        n_halos=n_halos.astype(np.int64),
        n_cen=n_cen,
        n_sat=n_sat,
        n_tot=n_tot,
    )


def align_halo_masses_by_hmf(
    source_masses: np.ndarray,
    target_masses: np.ndarray,
    source_volume: float,
    target_volume: float,
) -> np.ndarray:
    """Abundance-match source halo masses to reproduce the target cumulative HMF.

    Implements the procedure from arXiv:2211.11745 Sec. 6.1 & arXiv:2305.09637 Sec. 6.2
    (Fig. 8 right panel) used to compare HODs across different cosmologies or DMO vs Hydro.
    """
    src = np.asarray(source_masses, dtype=np.float64)
    tgt = np.asarray(target_masses, dtype=np.float64)

    tgt_sorted = np.sort(tgt)[::-1]
    n_tgt = (np.arange(len(tgt_sorted), dtype=np.float64) + 0.5) / float(target_volume)
    log_n_tgt = np.log10(n_tgt)
    log_m_tgt = np.log10(np.maximum(tgt_sorted, 1.0))
    keep = np.concatenate([[True], np.diff(log_n_tgt) > 0.0])
    interp = PchipInterpolator(log_n_tgt[keep], log_m_tgt[keep], extrapolate=True)

    src_order = np.argsort(-src, kind="mergesort")
    n_src = (np.arange(len(src), dtype=np.float64) + 0.5) / float(source_volume)
    mapped_log_m_sorted = interp(np.log10(n_src))

    out = np.empty_like(src)
    out[src_order] = np.power(10.0, mapped_log_m_sorted)
    return out


def zheng05_ncen(log_m: np.ndarray, log_m_min: float, sigma_log_m: float) -> np.ndarray:
    """Zheng et al. (2005) central halo occupation (arXiv:2305.09637 Eq. 16)."""
    return 0.5 * (1.0 + erf((log_m - log_m_min) / np.maximum(sigma_log_m, 1e-4)))


def zheng05_nsat(log_m: np.ndarray, log_m_cut: float, log_m1: float, alpha: float) -> np.ndarray:
    """Zheng et al. (2005) satellite halo occupation (arXiv:2305.09637 Eq. 15)."""
    m = np.power(10.0, log_m)
    m_cut = 10.0**log_m_cut
    m1 = 10.0**log_m1
    diff = np.maximum(m - m_cut, 0.0)
    return np.where(diff > 0.0, np.power(diff / m1, alpha), 0.0)


@dataclass(frozen=True)
class Zheng05HODParams:
    """Five-parameter Zheng et al. (2005) HOD fit (arXiv:2305.09637 Table 2)."""

    log_m_min: float
    sigma_log_m: float
    log_m_cut: float
    log_m1: float
    alpha: float


def fit_zheng05_hod(
    log_m: np.ndarray,
    n_cen: np.ndarray,
    n_sat: np.ndarray,
    min_halos_mask: np.ndarray | None = None,
) -> Zheng05HODParams:
    """Fit Zheng et al. (2005) 5-parameter HOD separately to <N_cen(M)> and <N_sat(M)>."""
    lm = np.asarray(log_m, dtype=np.float64)
    nc = np.asarray(n_cen, dtype=np.float64)
    ns = np.asarray(n_sat, dtype=np.float64)

    base_mask = np.isfinite(nc) & np.isfinite(ns)
    if min_halos_mask is not None:
        base_mask &= np.asarray(min_halos_mask, dtype=bool)

    # 1. Fit central occupation
    cen_mask = base_mask & (nc >= 0.0)
    lm_c, nc_c = lm[cen_mask], nc[cen_mask]
    # Initial guess near where n_cen crosses 0.5
    cross = np.argmin(np.abs(nc_c - 0.5))
    p0_cen = [float(lm_c[cross]), 0.4]
    popt_cen, _ = curve_fit(
        zheng05_ncen,
        lm_c,
        nc_c,
        p0=p0_cen,
        bounds=([lm_c.min() - 1.0, 0.02], [lm_c.max() + 1.0, 2.5]),
        maxfev=10000,
    )

    # 2. Fit satellite occupation (in log space where n_sat > 0 for dynamic range stability)
    sat_mask = base_mask & (ns > 1e-3)
    lm_s, ns_s = lm[sat_mask], ns[sat_mask]
    if len(lm_s) < 3:
        raise ValueError("Need at least 3 mass bins with <N_sat> > 1e-3 to fit satellite HOD.")

    def _log_nsat_model(x: np.ndarray, lm_cut: float, lm1: float, a: float) -> np.ndarray:
        val = zheng05_nsat(x, lm_cut, lm1, a)
        return np.log10(np.maximum(val, 1e-12))

    p0_sat = [float(lm_s.min() - 0.3), float(lm_s[np.argmin(np.abs(ns_s - 1.0))]), 1.0]
    popt_sat, _ = curve_fit(
        _log_nsat_model,
        lm_s,
        np.log10(ns_s),
        p0=p0_sat,
        bounds=([lm_s.min() - 2.0, lm_s.min() - 1.0, 0.2], [lm_s.max(), lm_s.max() + 2.0, 2.5]),
        maxfev=20000,
    )

    return Zheng05HODParams(
        log_m_min=float(popt_cen[0]),
        sigma_log_m=float(popt_cen[1]),
        log_m_cut=float(popt_sat[0]),
        log_m1=float(popt_sat[1]),
        alpha=float(popt_sat[2]),
    )


def measure_vmax_completeness(
    gal_cat: GalaxyCatalog,
    subhalo_cat: SubhaloCatalog,
    log_vmax_bins: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute V_max velocity function & completeness ratio (arXiv:2305.09637 Fig. 2)."""
    lv_all = np.log10(np.maximum(subhalo_cat.vmax, 1.0))
    lv_gal = np.log10(np.maximum(gal_cat.vmax, 1.0))
    dlogv = np.diff(log_vmax_bins)
    c_all, _ = np.histogram(lv_all, bins=log_vmax_bins)
    c_gal, _ = np.histogram(lv_gal, bins=log_vmax_bins)
    phi_all = c_all / (subhalo_cat.box_volume * dlogv)
    phi_gal = c_gal / (gal_cat.box_volume * dlogv)
    with np.errstate(divide="ignore", invalid="ignore"):
        completeness = np.where(c_all > 0, c_gal / c_all, np.nan)
    centers = 0.5 * (log_vmax_bins[:-1] + log_vmax_bins[1:])
    return centers, phi_all, phi_gal, completeness
