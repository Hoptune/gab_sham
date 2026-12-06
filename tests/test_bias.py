"""Tier 1 tests: Paranjape+2018 object-by-object linear bias exact mathematical identities."""

from __future__ import annotations

import numpy as np
import pytest

from gab_sham.bias import _assign_density_grid, compute_bias_field, compute_individual_bias


@pytest.mark.parametrize("assignment", ["ngp", "cic"])
def test_mean_b1_equals_cross_power_ratio_exact(assignment: str) -> None:
    """Exact Paranjape+2018 Eq. (7)-(8) identity:

        < b_1 >_{h in C} == [ sum_s N_s * P_hm(k_s) / P_mm(k_s) ] / [ sum_s N_s ]

    must hold to machine precision for ANY subset C of objects when matching NGP/CIC weights.
    """
    rng = np.random.default_rng(123)
    box_size = 100.0
    ngrid = 16
    k_min, k_max = 0.06, 0.35

    # Clustered DM field: mixture of localized overdensities + uniform background
    centers = rng.uniform(0.0, box_size, size=(12, 3))
    dm_cluster = np.mod(
        centers[rng.integers(0, 12, size=6000)] + rng.normal(0.0, 5.0, size=(6000, 3)),
        box_size,
    )
    dm_bg = rng.uniform(0.0, box_size, size=(6000, 3))
    dm_pos = np.vstack([dm_cluster, dm_bg])

    # Biased halo subset preferentially near centers
    halo_pos = np.mod(
        centers[rng.integers(0, 12, size=400)] + rng.normal(0.0, 3.0, size=(400, 3)),
        box_size,
    )

    b1_halos = compute_individual_bias(
        object_positions=halo_pos,
        dm_positions=dm_pos,
        box_size=box_size,
        ngrid=ngrid,
        k_min=k_min,
        k_max=k_max,
        n_kbins=5,
        assignment=assignment,
    )

    # Independent direct calculation of P_hm(k) / P_mm(k) via traditional FFT cross-power
    rho_m = _assign_density_grid(dm_pos, box_size, ngrid, assignment=assignment)
    delta_m = rho_m / np.mean(rho_m) - 1.0
    rho_h = _assign_density_grid(halo_pos, box_size, ngrid, assignment=assignment)
    delta_h = rho_h / np.mean(rho_h) - 1.0

    n_cells = float(ngrid**3)
    v_box = box_size**3
    dm_k = np.fft.fftn(delta_m) / n_cells
    dh_k = np.fft.fftn(delta_h) / n_cells

    freq = np.fft.fftfreq(ngrid, d=box_size / ngrid) * (2.0 * np.pi)
    kx, ky, kz = np.meshgrid(freq, freq, freq, indexing="ij")
    kmag = np.sqrt(kx**2 + ky**2 + kz**2)

    edges = np.linspace(k_min, k_max, 6)
    num = 0.0
    den = 0
    for b in range(5):
        mask = (kmag >= edges[b]) & (kmag <= edges[b + 1] if b == 4 else kmag < edges[b + 1]) & (kmag > 0.0)
        n_k = int(np.sum(mask))
        if n_k == 0:
            continue
        p_mm = float(np.mean(v_box * (dm_k[mask] * np.conj(dm_k[mask])).real))
        p_hm = float(np.mean(v_box * (dh_k[mask] * np.conj(dm_k[mask])).real))
        num += n_k * (p_hm / p_mm)
        den += n_k

    b_trad = num / float(den)
    assert np.isclose(np.mean(b1_halos), b_trad, rtol=1e-11, atol=1e-11)
    # Biased halos near overdense peaks must have b_trad > 1
    assert b_trad > 1.2


def test_b1_peaks_exceed_voids() -> None:
    """Objects placed at density peaks must have higher b_1 than objects in voids."""
    box_size = 100.0
    ngrid = 16
    rng = np.random.default_rng(9)
    # Single strong peak at (50, 50, 50) + uniform background
    peak = np.mod(50.0 + rng.normal(0.0, 6.0, size=(4000, 3)), box_size)
    bg = rng.uniform(0.0, box_size, size=(8000, 3))
    dm_pos = np.vstack([peak, bg])

    b1_grid, k_c, pk_mm, n_modes = compute_bias_field(
        dm_positions=dm_pos, box_size=box_size, ngrid=ngrid, k_min=0.06, k_max=0.25, assignment="ngp"
    )
    assert len(k_c) > 0 and np.all(pk_mm > 0.0) and np.all(n_modes > 0)

    probe_pts = np.array([[50.0, 50.0, 50.0], [5.0, 5.0, 5.0]])
    b1_pts = compute_individual_bias(
        probe_pts, dm_pos, box_size=box_size, ngrid=ngrid, k_min=0.06, k_max=0.25, assignment="ngp"
    )
    assert b1_pts[0] > 1.0
    assert b1_pts[1] < 0.0
    assert b1_pts[0] > b1_pts[1]
