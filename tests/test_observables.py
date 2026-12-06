"""Tier 1 tests: Clustering (xi_r, w_p, xi_0, xi_2) and GGL (DeltaSigma) accuracy & backends."""

from __future__ import annotations

import numpy as np
import pytest

from gab_sham.cosmology import PLANCK_2305, RHO_CRIT_0
from gab_sham.observables import (
    HAS_CORRFUNC,
    compute_covariance_from_samples,
    compute_delta_sigma,
    compute_multipoles,
    compute_wp,
    compute_xi_r,
)


@pytest.mark.skipif(not HAS_CORRFUNC, reason="Corrfunc not installed")
def test_corrfunc_matches_kdtree_exact() -> None:
    """Corrfunc and periodic cKDTree backends must match identically across all observables."""
    rng = np.random.default_rng(31)
    box_size = 60.0
    centers = rng.uniform(0.0, box_size, size=(15, 3))
    gal_pos = np.mod(centers[rng.integers(0, 15, size=300)] + rng.normal(0.0, 2.5, size=(300, 3)), box_size)
    gal_vel = rng.normal(0.0, 300.0, size=(300, 3))
    dm_pos = np.mod(
        np.vstack(
            [
                centers[rng.integers(0, 15, size=1500)] + rng.normal(0.0, 3.0, size=(1500, 3)),
                rng.uniform(0.0, box_size, size=(1500, 3)),
            ]
        ),
        box_size,
    )

    r_bins = np.geomspace(0.5, 12.0, 7)
    pi_max = 15.0
    rsd_fac = PLANCK_2305.rsd_factor(0.364)

    _, xi_cf = compute_xi_r(gal_pos, box_size, r_bins, backend="corrfunc")
    _, xi_kd = compute_xi_r(gal_pos, box_size, r_bins, backend="kdtree")
    assert np.allclose(xi_cf, xi_kd, rtol=1e-10, atol=1e-10)

    _, wp_cf = compute_wp(gal_pos, box_size, r_bins, pi_max=pi_max, vel=gal_vel, rsd_factor=rsd_fac, backend="corrfunc")
    _, wp_kd = compute_wp(gal_pos, box_size, r_bins, pi_max=pi_max, vel=gal_vel, rsd_factor=rsd_fac, backend="kdtree")
    assert np.allclose(wp_cf, wp_kd, rtol=1e-10, atol=1e-10)

    _, m_cf = compute_multipoles(gal_pos, gal_vel, box_size, r_bins, rsd_factor=rsd_fac, backend="corrfunc")
    _, m_kd = compute_multipoles(gal_pos, gal_vel, box_size, r_bins, rsd_factor=rsd_fac, backend="kdtree")
    assert np.allclose(m_cf[0], m_kd[0], rtol=1e-10, atol=1e-10)
    assert np.allclose(m_cf[2], m_kd[2], rtol=1e-10, atol=1e-10)

    _, ds_cf = compute_delta_sigma(gal_pos, dm_pos, box_size, r_bins, pi_max=pi_max, omega_m=0.31, backend="corrfunc")
    _, ds_kd = compute_delta_sigma(gal_pos, dm_pos, box_size, r_bins, pi_max=pi_max, omega_m=0.31, backend="kdtree")
    assert np.allclose(ds_cf, ds_kd, rtol=1e-10, atol=1e-10)


def test_delta_sigma_analytic_sis_halo() -> None:
    """Analytic check: for a 2D-projected SIS halo Sigma(R) = M_tot / (2 pi R_max R),

        DeltaSigma(R) = Sigma_bar(<= R) - Sigma(R) = Sigma(R) = M_tot / (2 pi R_max R)

    for all R < R_max (independent of uniform periodic background!).
    """
    rng = np.random.default_rng(77)
    box_size = 100.0
    omega_m = 0.31
    pi_max = 30.0
    r_max_halo = 8.0

    # Place a single lens galaxy at box center
    gal_pos = np.array([[50.0, 50.0, 50.0]])
    # Draw N_halo DM particles with radial PDF p(r) = 1 / R_max on [0, R_max] in 2D cylinder
    # => surface number density n(R) = N_halo / (2 pi R_max R) => exact SIS profile!
    n_halo_p = 120000
    n_bg_p = 40000
    r_cyl = rng.uniform(0.0, r_max_halo, size=n_halo_p)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n_halo_p)
    z_cyl = rng.uniform(-5.0, 5.0, size=n_halo_p)  # completely inside |z| < pi_max
    dm_halo = np.column_stack(
        [50.0 + r_cyl * np.cos(phi), 50.0 + r_cyl * np.sin(phi), 50.0 + z_cyl]
    )
    dm_bg = rng.uniform(0.0, box_size, size=(n_bg_p, 3))
    dm_pos = np.mod(np.vstack([dm_halo, dm_bg]), box_size)

    rp_bins = np.geomspace(0.3, 4.0, 6)
    rp_c, ds = compute_delta_sigma(
        gal_pos=gal_pos,
        dm_pos=dm_pos,
        box_size=box_size,
        rp_bins=rp_bins,
        pi_max=pi_max,
        omega_m=omega_m,
        n_sub_bins=6,
        average_los=False,
        los_axis=2,
    )

    # Analytic SIS prediction in h Msun pc^-2
    m_part_lens = omega_m * RHO_CRIT_0 * 1e-12 * (box_size**3) / float(n_halo_p + n_bg_p)
    m_halo_lens = m_part_lens * float(n_halo_p)
    # Exact area-weighted average of 1/R over [r_in, r_out] is 2 / (r_in + r_out)
    inv_r_area = 2.0 / (rp_bins[:-1] + rp_bins[1:])
    ds_analytic = (m_halo_lens / (2.0 * np.pi * r_max_halo)) * inv_r_area

    assert np.allclose(ds, ds_analytic, rtol=0.04)


def test_periodic_translation_invariance_and_covariance() -> None:
    """Shifting all particles across periodic boundaries must leave w_p and DeltaSigma invariant."""
    rng = np.random.default_rng(55)
    box_size = 50.0
    gal = rng.uniform(0.0, box_size, size=(400, 3))
    dm = rng.uniform(0.0, box_size, size=(2000, 3))
    shift = np.array([27.3, 41.8, 13.5])
    rp_bins = np.geomspace(0.5, 10.0, 6)

    _, wp1 = compute_wp(gal, box_size, rp_bins, pi_max=15.0)
    _, wp2 = compute_wp(np.mod(gal + shift, box_size), box_size, rp_bins, pi_max=15.0)
    assert np.allclose(wp1, wp2, rtol=1e-12, atol=1e-12)

    _, ds1 = compute_delta_sigma(gal, dm, box_size, rp_bins, pi_max=15.0)
    _, ds2 = compute_delta_sigma(np.mod(gal + shift, box_size), np.mod(dm + shift, box_size), box_size, rp_bins, pi_max=15.0)
    assert np.allclose(ds1, ds2, rtol=1e-12, atol=1e-12)

    # Sample covariance with 5% diagonal floor (arXiv:2211.11745 Sec. 3.2)
    fake_samples = rng.normal(10.0, 1.0, size=(64, 5))
    cov0 = compute_covariance_from_samples(fake_samples, fractional_diag_floor=0.0)
    cov5 = compute_covariance_from_samples(fake_samples, fractional_diag_floor=0.05)
    assert cov5.shape == (5, 5)
    assert np.all(np.diag(cov5) > np.diag(cov0))
