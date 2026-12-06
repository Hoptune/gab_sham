"""Tier 2 tests: Croton+2007 shuffling GAB, Zheng+2005 HOD fitting, HMF alignment, Vmax completeness."""

from __future__ import annotations

import numpy as np

from gab_sham import (
    PLANCK_2305,
    SHAMeModel,
    SHAMeParams,
    align_halo_masses_by_hmf,
    fit_zheng05_hod,
    generate_synthetic_catalog,
    measure_galaxy_assembly_bias,
    measure_hod,
    measure_vmax_completeness,
    shuffle_galaxies_croton2007,
)
from gab_sham.diagnostics import zheng05_ncen, zheng05_nsat
from gab_sham.observables import compute_xi_r


def test_croton2007_shuffling_preserves_1halo_and_detects_gab_sign() -> None:
    """Croton+2007 shuffling preserves 1-halo clustering while detecting positive/negative GAB."""
    cat, _ = generate_synthetic_catalog(
        box_size=110.0, n_halos=4500, n_dm=25000, cosmology=PLANCK_2305, seed=88
    )
    model = SHAMeModel(cat)
    n_target = 1.5e-3

    # High positive vs negative assembly bias mocks
    g_pos = model.populate(SHAMeParams(0.9, 0.2, 0.5, 0.0, 7.0), n_target, rng=np.random.default_rng(1))
    g_neg = model.populate(SHAMeParams(0.9, 0.2, -0.5, 0.0, 7.0), n_target, rng=np.random.default_rng(1))

    # Verify shuffling preserves exact small-scale 1-halo pair counts (r < 0.25 h^-1 Mpc)
    shuf_pos = shuffle_galaxies_croton2007(g_pos, cat, dlog_mass=0.1, rng=np.random.default_rng(2))
    r_1h = np.array([0.02, 0.2])
    _, xi_orig_1h = compute_xi_r(g_pos.pos, cat.box_size, r_1h)
    _, xi_shuf_1h = compute_xi_r(shuf_pos, cat.box_size, r_1h)
    assert np.isclose(xi_orig_1h[0], xi_shuf_1h[0], rtol=0.05)

    # On large scales (r > 3 h^-1 Mpc), f_k = +1 must give xi/xi_shuf > 1 and f_k = -1 < 1
    r_bins = np.geomspace(3.0, 18.0, 5)
    _, gab_pos, _, _ = measure_galaxy_assembly_bias(g_pos, cat, r_bins, n_shuffles=6, seed=10)
    _, gab_neg, _, _ = measure_galaxy_assembly_bias(g_neg, cat, r_bins, n_shuffles=6, seed=10)
    assert np.nanmean(gab_pos) > 1.15
    assert np.nanmean(gab_neg) < 0.85
    assert np.nanmean(gab_pos) > np.nanmean(gab_neg)


def test_zheng05_hod_fit_recovery_and_hmf_alignment() -> None:
    """Verify Zheng+2005 5-parameter HOD recovery and cumulative HMF mass alignment."""
    log_m = np.linspace(12.0, 15.0, 31)
    true_cen = (13.46, 0.90)
    true_sat = (12.90, 14.01, 1.14)
    nc = zheng05_ncen(log_m, *true_cen)
    ns = zheng05_nsat(log_m, *true_sat)

    fit = fit_zheng05_hod(log_m, nc, ns)
    assert np.isclose(fit.log_m_min, true_cen[0], atol=1e-3)
    assert np.isclose(fit.sigma_log_m, true_cen[1], atol=1e-3)
    assert np.isclose(fit.log_m_cut, true_sat[0], atol=1e-2)
    assert np.isclose(fit.log_m1, true_sat[1], atol=1e-2)
    assert np.isclose(fit.alpha, true_sat[2], atol=1e-2)

    # HMF abundance-matching mass alignment: shifting source masses by 0.2 dex must align back exactly
    rng = np.random.default_rng(14)
    tgt_m = np.power(10.0, rng.uniform(12.0, 14.5, size=2000))
    src_m = tgt_m * (10.0**(-0.2))  # systematically lower masses (like Low S8 vs Planck)
    aligned = align_halo_masses_by_hmf(src_m, tgt_m, source_volume=100.0**3, target_volume=100.0**3)
    assert np.allclose(np.sort(aligned), np.sort(tgt_m), rtol=1e-2)


def test_hod_and_vmax_completeness_on_shame_mock() -> None:
    """Verify HOD and V_max completeness measurement on a SHAMe mock catalog."""
    cat, _ = generate_synthetic_catalog(box_size=100.0, n_halos=3000, n_dm=15000, seed=66)
    model = SHAMeModel(cat)
    gal = model.populate(SHAMeParams(0.6, 0.0, 0.1, 0.0, 6.0), 1.5e-3, rng=np.random.default_rng(66))

    hod = measure_hod(gal, cat, log_m_bins=np.linspace(11.6, 14.6, 16))
    valid = hod.n_halos > 0
    assert np.all(hod.n_cen[valid] <= 1.0 + 1e-12)
    assert np.allclose(hod.n_tot[valid], hod.n_cen[valid] + hod.n_sat[valid])

    vc, phi_all, phi_gal, comp = measure_vmax_completeness(gal, cat, log_vmax_bins=np.linspace(1.5, 3.2, 12))
    assert len(vc) == 11
    finite = np.isfinite(comp)
    assert np.all((comp[finite] >= 0.0) & (comp[finite] <= 1.0 + 1e-12))
