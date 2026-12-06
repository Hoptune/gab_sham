"""Galaxy clustering (w_p, xi_0, xi_2, xi_4, xi_r) and galaxy-galaxy lensing (DeltaSigma).

Implements the exact observables and 3-axis LOS averaging from:
- Contreras et al. (2023a), arXiv:2211.11745 Sec. 3.1 (Eqs. 2-6)
- Contreras, Chaves-Montero & Angulo (2023), arXiv:2305.09637 Sec. 3.1 (Eqs. 2-7)

Uses `Corrfunc` when available for C/SIMD speed, with an exact periodic `scipy.spatial.cKDTree`
fallback that agrees to machine precision.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .cosmology import RHO_CRIT_0

try:
    from Corrfunc.theory import DD as _cf_DD
    from Corrfunc.theory import DDrppi as _cf_DDrppi
    from Corrfunc.theory import DDsmu as _cf_DDsmu
    from Corrfunc.theory import wp as _cf_wp

    HAS_CORRFUNC = True
except Exception:
    HAS_CORRFUNC = False


def _select_backend(backend: str) -> str:
    b = backend.lower()
    if b == "auto":
        return "corrfunc" if HAS_CORRFUNC else "kdtree"
    if b == "corrfunc":
        if not HAS_CORRFUNC:
            raise ImportError("Corrfunc backend requested but Corrfunc is not installed.")
        return "corrfunc"
    if b == "kdtree":
        return "kdtree"
    raise ValueError(f"Unknown backend '{backend}'. Choose 'auto', 'corrfunc', or 'kdtree'.")


def apply_rsd(
    pos: np.ndarray,
    vel: np.ndarray,
    box_size: float,
    los_axis: int,
    rsd_factor: float,
) -> np.ndarray:
    """Apply periodic redshift-space distortions along coordinate axis `los_axis` (0, 1, or 2)."""
    shifted = np.array(pos, dtype=np.float64, copy=True)
    shifted[:, los_axis] = np.mod(shifted[:, los_axis] + vel[:, los_axis] * rsd_factor, box_size)
    return shifted


def _rotate_los_to_z(pos: np.ndarray, los_axis: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return contiguous (x, y, z) arrays with `los_axis` mapped to z."""
    if los_axis == 2:
        return (
            np.ascontiguousarray(pos[:, 0], dtype=np.float64),
            np.ascontiguousarray(pos[:, 1], dtype=np.float64),
            np.ascontiguousarray(pos[:, 2], dtype=np.float64),
        )
    if los_axis == 0:
        return (
            np.ascontiguousarray(pos[:, 1], dtype=np.float64),
            np.ascontiguousarray(pos[:, 2], dtype=np.float64),
            np.ascontiguousarray(pos[:, 0], dtype=np.float64),
        )
    if los_axis == 1:
        return (
            np.ascontiguousarray(pos[:, 2], dtype=np.float64),
            np.ascontiguousarray(pos[:, 0], dtype=np.float64),
            np.ascontiguousarray(pos[:, 1], dtype=np.float64),
        )
    raise ValueError(f"los_axis must be 0, 1, or 2; got {los_axis}.")


def _periodic_delta(a: np.ndarray, b: np.ndarray, box_size: float) -> np.ndarray:
    d = a - b
    d -= box_size * np.round(d / box_size)
    return d


def _kdtree_rp_pi_counts(
    pos1: np.ndarray,
    pos2: np.ndarray,
    box_size: float,
    rp_bins: np.ndarray,
    pi_max: float,
    autocorr: bool,
) -> np.ndarray:
    """Exact periodic pair counts in 2D projected radius bins with |r_parallel| < pi_max."""
    # Map coordinates so axis 2 is LOS
    xy1 = np.mod(pos1[:, :2], box_size)
    z1 = np.mod(pos1[:, 2], box_size)
    xy2 = np.mod(pos2[:, :2], box_size)
    z2 = np.mod(pos2[:, 2], box_size)

    r_max = float(rp_bins[-1])
    tree1 = cKDTree(xy1, boxsize=box_size)
    tree2 = tree1 if autocorr else cKDTree(xy2, boxsize=box_size)

    counts = np.zeros(len(rp_bins) - 1, dtype=np.float64)
    # Process in chunks to keep memory bounded
    chunk = 2048
    n1 = len(xy1)
    for start in range(0, n1, chunk):
        end = min(start + chunk, n1)
        neighbors = tree1.query_ball_tree(tree2, r=r_max) if (start == 0 and end == n1 and n1 <= chunk) else [
            tree2.query_ball_point(xy1[i], r=r_max) for i in range(start, end)
        ]
        i_list = []
        j_list = []
        for local_i, nbrs in enumerate(neighbors):
            if not nbrs:
                continue
            gi = start + local_i
            arr_j = np.asarray(nbrs, dtype=np.int64)
            if autocorr:
                arr_j = arr_j[arr_j != gi]
                if len(arr_j) == 0:
                    continue
            i_list.append(np.full(len(arr_j), gi, dtype=np.int64))
            j_list.append(arr_j)
        if not i_list:
            continue
        ii = np.concatenate(i_list)
        jj = np.concatenate(j_list)
        dz = np.abs(_periodic_delta(z1[ii], z2[jj], box_size))
        pi_mask = dz < pi_max
        if not np.any(pi_mask):
            continue
        ii = ii[pi_mask]
        jj = jj[pi_mask]
        dx = _periodic_delta(xy1[ii, 0], xy2[jj, 0], box_size)
        dy = _periodic_delta(xy1[ii, 1], xy2[jj, 1], box_size)
        rp = np.hypot(dx, dy)
        hist, _ = np.histogram(rp, bins=rp_bins)
        counts += hist

    return counts


def compute_xi_r(
    pos: np.ndarray,
    box_size: float,
    r_bins: np.ndarray,
    nthreads: int = 1,
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute real-space 3D two-point autocorrelation function xi(r) in a periodic box.

    Returns
    -------
    r_centers : ndarray
        Geometric bin centers sqrt(r_in * r_out).
    xi : ndarray
        3D autocorrelation function xi(r) using the Peebles-Hauser periodic estimator DD/RR - 1.
    """
    pos = np.mod(np.asarray(pos, dtype=np.float64), box_size)
    r_bins = np.asarray(r_bins, dtype=np.float64)
    n_gal = len(pos)
    if n_gal < 2:
        raise ValueError("Need at least 2 galaxies to compute xi(r).")

    b = _select_backend(backend)
    if b == "corrfunc":
        res = _cf_DD(
            autocorr=1,
            nthreads=nthreads,
            binfile=r_bins,
            X1=np.ascontiguousarray(pos[:, 0]),
            Y1=np.ascontiguousarray(pos[:, 1]),
            Z1=np.ascontiguousarray(pos[:, 2]),
            periodic=True,
            boxsize=box_size,
        )
        dd = np.asarray(res["npairs"], dtype=np.float64)
    else:
        tree = cKDTree(pos, boxsize=box_size)
        cum = tree.count_neighbors(tree, r_bins, cumulative=True).astype(np.float64)
        # Subtract self-pairs (present in cum[k] for all r_bins[k] >= 0)
        dd = np.diff(cum)

    v_shell = (4.0 / 3.0) * np.pi * (r_bins[1:] ** 3 - r_bins[:-1] ** 3)
    rr = float(n_gal) * float(n_gal - 1) * (v_shell / (box_size**3))
    xi = dd / rr - 1.0
    r_centers = np.sqrt(r_bins[:-1] * r_bins[1:])
    return r_centers, xi


def compute_wp(
    pos: np.ndarray,
    box_size: float,
    rp_bins: np.ndarray,
    pi_max: float = 100.0,
    vel: np.ndarray | None = None,
    rsd_factor: float | None = None,
    average_los: bool = True,
    los_axis: int = 2,
    nthreads: int = 1,
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute projected two-point correlation function w_p(r_p) [h^-1 Mpc].

    Matches Eq. (2) of arXiv:2211.11745 & arXiv:2305.09637:
        w_p(r_p) = 2 * integral_0^{pi_max} xi(r_p, r_pi) d r_pi
    Averaged over all three coordinate axes as LOS when `average_los=True`.
    """
    pos = np.mod(np.asarray(pos, dtype=np.float64), box_size)
    rp_bins = np.asarray(rp_bins, dtype=np.float64)
    n_gal = len(pos)
    if n_gal < 2:
        raise ValueError("Need at least 2 galaxies to compute w_p.")

    b = _select_backend(backend)
    axes = (0, 1, 2) if average_los else (los_axis,)
    wp_accum = np.zeros(len(rp_bins) - 1, dtype=np.float64)
    area = np.pi * (rp_bins[1:] ** 2 - rp_bins[:-1] ** 2)
    v_cyl = area * (2.0 * pi_max)
    # Match Corrfunc.theory.wp exact RR = N * (N - 1) * V_cyl / V_box (distinct pairs i != j)
    rr_cyl = float(n_gal) * float(n_gal - 1) * (v_cyl / (box_size**3))

    for ax in axes:
        p_use = apply_rsd(pos, vel, box_size, ax, rsd_factor) if (vel is not None and rsd_factor is not None) else pos
        x, y, z = _rotate_los_to_z(p_use, ax)
        if b == "corrfunc":
            res = _cf_wp(
                boxsize=box_size,
                pimax=float(pi_max),
                nthreads=nthreads,
                binfile=rp_bins,
                X=x,
                Y=y,
                Z=z,
            )
            wp_accum += np.asarray(res["wp"], dtype=np.float64)
        else:
            rot_pos = np.column_stack([x, y, z])
            dd = _kdtree_rp_pi_counts(rot_pos, rot_pos, box_size, rp_bins, float(pi_max), autocorr=True)
            # Integral 2 * int_0^{pi_max} (DD/RR - 1) dpi == 2 * pi_max * (DD_cyl / RR_cyl - 1)
            wp_accum += 2.0 * float(pi_max) * (dd / rr_cyl - 1.0)

    wp_mean = wp_accum / float(len(axes))
    rp_centers = np.sqrt(rp_bins[:-1] * rp_bins[1:])
    return rp_centers, wp_mean


def compute_multipoles(
    pos: np.ndarray,
    vel: np.ndarray | None,
    box_size: float,
    s_bins: np.ndarray,
    rsd_factor: float | None = None,
    nmu_bins: int = 40,
    ells: tuple[int, ...] = (0, 2),
    average_los: bool = True,
    los_axis: int = 2,
    nthreads: int = 1,
    backend: str = "auto",
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Compute redshift-space correlation function multipoles xi_ell(s) (ell = 0, 2, 4).

    Matches Eq. (3) of arXiv:2211.11745 & arXiv:2305.09637:
        xi_ell(s) = ((2 ell + 1) / 2) * integral_{-1}^{1} xi(s, mu) P_ell(mu) d mu
                  = (2 ell + 1) * integral_{0}^{1} xi(s, mu) P_ell(mu) d mu  (for even ell)
    """
    pos = np.mod(np.asarray(pos, dtype=np.float64), box_size)
    s_bins = np.asarray(s_bins, dtype=np.float64)
    n_gal = len(pos)
    if n_gal < 2:
        raise ValueError("Need at least 2 galaxies to compute multipoles.")

    n_s = len(s_bins) - 1
    mu_edges = np.linspace(0.0, 1.0, nmu_bins + 1)
    mu_mid = 0.5 * (mu_edges[:-1] + mu_edges[1:])
    dmu = 1.0 / float(nmu_bins)

    def _legendre(ell: int, mu: np.ndarray) -> np.ndarray:
        if ell == 0:
            return np.ones_like(mu)
        if ell == 2:
            return 0.5 * (3.0 * mu**2 - 1.0)
        if ell == 4:
            return 0.125 * (35.0 * mu**4 - 30.0 * mu**2 + 3.0)
        raise ValueError(f"Unsupported multipole order ell={ell}; expected 0, 2, or 4.")

    v_shell = (4.0 / 3.0) * np.pi * (s_bins[1:] ** 3 - s_bins[:-1] ** 3)
    rr_smu = float(n_gal) * float(n_gal - 1) * (v_shell[:, None] * dmu / (box_size**3))

    b = _select_backend(backend)
    axes = (0, 1, 2) if average_los else (los_axis,)
    xi_smu_accum = np.zeros((n_s, nmu_bins), dtype=np.float64)

    for ax in axes:
        p_use = apply_rsd(pos, vel, box_size, ax, rsd_factor) if (vel is not None and rsd_factor is not None) else pos
        x, y, z = _rotate_los_to_z(p_use, ax)
        if b == "corrfunc":
            res = _cf_DDsmu(
                autocorr=1,
                nthreads=nthreads,
                binfile=s_bins,
                mu_max=1.0,
                nmu_bins=nmu_bins,
                X1=x,
                Y1=y,
                Z1=z,
                periodic=True,
                boxsize=box_size,
            )
            dd = np.asarray(res["npairs"], dtype=np.float64).reshape(n_s, nmu_bins)
        else:
            rot_pos = np.column_stack([x, y, z])
            tree = cKDTree(rot_pos, boxsize=box_size)
            dd = np.zeros((n_s, nmu_bins), dtype=np.float64)
            s_max = float(s_bins[-1])
            for i in range(n_gal):
                nbrs = tree.query_ball_point(rot_pos[i], r=s_max)
                if len(nbrs) <= 1:
                    continue
                arr_j = np.asarray(nbrs, dtype=np.int64)
                arr_j = arr_j[arr_j != i]
                dx = _periodic_delta(x[i], x[arr_j], box_size)
                dy = _periodic_delta(y[i], y[arr_j], box_size)
                dz = _periodic_delta(z[i], z[arr_j], box_size)
                s = np.sqrt(dx**2 + dy**2 + dz**2)
                valid = (s >= s_bins[0]) & (s < s_bins[-1])
                if not np.any(valid):
                    continue
                mu = np.abs(dz[valid]) / np.maximum(s[valid], 1e-12)
                mu = np.clip(mu, 0.0, 1.0 - 1e-12)
                h2, _, _ = np.histogram2d(s[valid], mu, bins=[s_bins, mu_edges])
                dd += h2

        xi_smu_accum += dd / rr_smu - 1.0

    xi_smu = xi_smu_accum / float(len(axes))
    out: dict[int, np.ndarray] = {}
    for ell in ells:
        p_ell = _legendre(ell, mu_mid)
        out[ell] = (2.0 * ell + 1.0) * np.sum(xi_smu * p_ell[None, :], axis=1) * dmu

    s_centers = np.sqrt(s_bins[:-1] * s_bins[1:])
    return s_centers, out


def compute_delta_sigma(
    gal_pos: np.ndarray,
    dm_pos: np.ndarray,
    box_size: float,
    rp_bins: np.ndarray,
    pi_max: float = 100.0,
    omega_m: float = 0.310,
    n_sub_bins: int = 4,
    average_los: bool = True,
    los_axis: int = 2,
    nthreads: int = 1,
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute galaxy-galaxy lensing excess surface density DeltaSigma(r_p) [h Msun pc^-2].

    Matches Eqs. (4)-(6) of arXiv:2211.11745 & Eqs. (5)-(7) of arXiv:2305.09637:
        Sigma(r_p) = Omega_m rho_crit * int_{-pi_max}^{pi_max} xi_gm(r_p, r_pi) dr_pi
        Sigma_bar(<= r_p) = (2 / r_p^2) * int_0^{r_p} Sigma(r') r' dr'
        DeltaSigma(r_p) = Sigma_bar(<= r_p) - Sigma(r_p)

    Uses exact enclosed cylindrical DM counts inside r_min so the uniform background
    cancels identically and inner-radius truncation bias is eliminated. Each requested
    radial bin is subdivided into `n_sub_bins` log sub-bins for sub-percent accuracy.
    """
    gal_pos = np.mod(np.asarray(gal_pos, dtype=np.float64), box_size)
    dm_pos = np.mod(np.asarray(dm_pos, dtype=np.float64), box_size)
    rp_bins = np.asarray(rp_bins, dtype=np.float64)
    n_gal = len(gal_pos)
    n_dm = len(dm_pos)
    if n_gal == 0 or n_dm == 0:
        raise ValueError("gal_pos and dm_pos must be non-empty.")

    # Build subdivided bin edges plus an inner core bin [r_eps, rp_bins[0]]
    n_bins = len(rp_bins) - 1
    sub_edges_list = [1e-6]  # tiny non-zero lower edge accepted by Corrfunc
    for i in range(n_bins):
        sub_i = np.geomspace(rp_bins[i], rp_bins[i + 1], n_sub_bins + 1)
        if i == 0:
            sub_edges_list.extend(sub_i.tolist())
        else:
            sub_edges_list.extend(sub_i[1:].tolist())
    all_edges = np.asarray(sub_edges_list, dtype=np.float64)

    # Effective DM particle mass in lensing units: h Msun * 10^-12 (so / Mpc^2 gives h Msun pc^-2)
    rho_m_lens = omega_m * RHO_CRIT_0 * 1e-12  # (h Msun pc^-2) / (h^-1 Mpc)
    m_part_lens = rho_m_lens * (box_size**3) / float(n_dm)

    b = _select_backend(backend)
    axes = (0, 1, 2) if average_los else (los_axis,)
    # Accumulate pair counts across LOS directions
    npairs_total = np.zeros(len(all_edges) - 1, dtype=np.float64)

    for ax in axes:
        gx, gy, gz = _rotate_los_to_z(gal_pos, ax)
        dx, dy, dz = _rotate_los_to_z(dm_pos, ax)
        if b == "corrfunc":
            res = _cf_DDrppi(
                autocorr=0,
                nthreads=nthreads,
                pimax=float(pi_max),
                binfile=all_edges,
                X1=gx,
                Y1=gy,
                Z1=gz,
                X2=dx,
                Y2=dy,
                Z2=dz,
                periodic=True,
                boxsize=box_size,
            )
            # DDrppi returns bins ordered by (rp_bin, pi_bin) with n_pi = int(ceil(pimax))
            pairs_flat = np.asarray(res["npairs"], dtype=np.float64)
            n_rp_all = len(all_edges) - 1
            n_pi = len(pairs_flat) // n_rp_all
            npairs_total += pairs_flat.reshape(n_rp_all, n_pi).sum(axis=1)
        else:
            rot_g = np.column_stack([gx, gy, gz])
            rot_d = np.column_stack([dx, dy, dz])
            npairs_total += _kdtree_rp_pi_counts(rot_g, rot_d, box_size, all_edges, float(pi_max), autocorr=False)

    npairs_mean = npairs_total / float(len(axes))
    # Core pairs inside rp_bins[0] are in index 0; subdivided bins start at index 1
    core_pairs = npairs_mean[0]
    sub_pairs = npairs_mean[1:]
    sub_edges = all_edges[1:]

    # Raw surface mass density in each fine annulus [r_a, r_b]
    r_in = sub_edges[:-1]
    r_out = sub_edges[1:]
    annulus_area = np.pi * (r_out**2 - r_in**2)
    sigma_sub = (m_part_lens / float(n_gal)) * (sub_pairs / annulus_area)

    # Exact enclosed mass up to each sub-bin midpoint r_mid = sqrt(r_in * r_out)
    # Enclosed pairs inside r_in[k]: core_pairs + sum_{j < k} sub_pairs[j]
    cum_pairs_in = core_pairs + np.concatenate([[0.0], np.cumsum(sub_pairs[:-1])])
    r_mid = np.sqrt(r_in * r_out)
    # Add fractional mass from r_in to r_mid assuming constant Sigma in the fine sub-bin
    enc_mass_mid = (m_part_lens / float(n_gal)) * cum_pairs_in + sigma_sub * np.pi * (r_mid**2 - r_in**2)
    sigma_bar_mid = enc_mass_mid / (np.pi * r_mid**2)
    # Uniform background cancels identically in Sigma_bar - Sigma!
    ds_sub = sigma_bar_mid - sigma_sub

    # Area-weighted average of fine sub-bins within each requested bin
    ds_binned = np.empty(n_bins, dtype=np.float64)
    for i in range(n_bins):
        sl = slice(i * n_sub_bins, (i + 1) * n_sub_bins)
        w = annulus_area[sl]
        ds_binned[i] = float(np.sum(ds_sub[sl] * w) / np.sum(w))

    rp_centers = np.sqrt(rp_bins[:-1] * rp_bins[1:])
    return rp_centers, ds_binned


def compute_covariance_from_samples(
    samples: np.ndarray,
    fractional_diag_floor: float = 0.0,
) -> np.ndarray:
    """Compute sample covariance matrix from N mock sub-volumes (arXiv:2211.11745 Eq. 7).

    Parameters
    ----------
    samples : ndarray of shape (N_samples, N_obs)
        Concatenated summary observable vectors across N sub-volumes.
    fractional_diag_floor : float
        Optional fractional systematic floor added in quadrature to diagonal
        (e.g., 0.05 in arXiv:2211.11745 Sec. 3.2).
    """
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("samples must have shape (N_samples >= 2, N_obs).")
    mean = np.mean(arr, axis=0)
    diff = arr - mean[None, :]
    cov = (diff.T @ diff) / float(arr.shape[0])
    if fractional_diag_floor > 0.0:
        cov = cov + np.diag((fractional_diag_floor * mean) ** 2)
    return cov
