"""Tier 1 tests: Core SHAMe mathematical invariants, limits, and HDF5 I/O."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

from gab_sham import (
    PLANCK_2305,
    SHAMeModel,
    SHAMeParams,
    SubhaloCatalog,
    apply_assembly_bias_swapping,
    compute_dynamical_friction_time,
    generate_synthetic_catalog,
)


def test_dynamical_friction_scaling_and_units() -> None:
    """Check Eq. (1) of arXiv:2211.11745 & arXiv:2305.09637 analytical scalings."""
    t1 = compute_dynamical_friction_time(
        t_merger=1.0,
        d_host=np.array([0.5]),
        v_host=np.array([300.0]),
        m_host=np.array([1e13]),
        m_sub=np.array([1e11]),
        h=0.677,
    )[0]
    assert np.isfinite(t1) and t1 > 0.0

    # Linear in t_merger
    t2 = compute_dynamical_friction_time(
        t_merger=2.5,
        d_host=np.array([0.5]),
        v_host=np.array([300.0]),
        m_host=np.array([1e13]),
        m_sub=np.array([1e11]),
        h=0.677,
    )[0]
    assert np.isclose(t2, 2.5 * t1, rtol=1e-12)

    # Quadratic in d_host
    t_d = compute_dynamical_friction_time(
        t_merger=1.0,
        d_host=np.array([1.0]),
        v_host=np.array([300.0]),
        m_host=np.array([1e13]),
        m_sub=np.array([1e11]),
        h=0.677,
    )[0]
    assert np.isclose(t_d, 4.0 * t1, rtol=1e-12)


def test_assembly_bias_swapping_invariants() -> None:
    """Verify Contreras+2021a swapping preserves exact multisets, satellite fraction, and rank signs."""
    rng = np.random.default_rng(11)
    n = 1000
    # Single narrow V_peak bin split between centrals and satellites
    vpeak = rng.uniform(200.0, 205.0, size=n)
    m_r = rng.normal(-21.0, 0.5, size=n)
    b1 = rng.normal(1.5, 2.0, size=n)
    is_cen = rng.uniform(size=n) < 0.7

    for fk_c, fk_s in [(1.0, 1.0), (-1.0, -1.0), (1.0, -1.0), (0.0, 0.0), (0.4, -0.6)]:
        swapped = apply_assembly_bias_swapping(
            vpeak=vpeak,
            values=m_r,
            b1=b1,
            is_central=is_cen,
            f_k_cen=fk_c,
            f_k_sat=fk_s,
            higher_is_brighter=False,
            dlog_vpeak=0.2,
            min_bin_count=10,
            rng=np.random.default_rng(99),
        )
        # Exact multiset conservation separately for centrals and satellites
        assert np.allclose(np.sort(swapped[is_cen]), np.sort(m_r[is_cen]))
        assert np.allclose(np.sort(swapped[~is_cen]), np.sort(m_r[~is_cen]))

        # Exact satellite fraction conservation at any magnitude cut
        cut = np.median(m_r)
        assert np.sum((swapped < cut) & is_cen) == np.sum((m_r < cut) & is_cen)
        assert np.sum((swapped < cut) & (~is_cen)) == np.sum((m_r < cut) & (~is_cen))

        # Check exact rank correlation at extrema: brighter = -M_r
        rho_c = spearmanr(b1[is_cen], -swapped[is_cen]).statistic
        rho_s = spearmanr(b1[~is_cen], -swapped[~is_cen]).statistic
        if fk_c == 1.0:
            assert np.isclose(rho_c, 1.0, atol=1e-12)
        elif fk_c == -1.0:
            assert np.isclose(rho_c, -1.0, atol=1e-12)
        if fk_s == 1.0:
            assert np.isclose(rho_s, 1.0, atol=1e-12)
        elif fk_s == -1.0:
            assert np.isclose(rho_s, -1.0, atol=1e-12)


def test_shame_populate_limits_and_conservation(tmp_path: Path) -> None:
    """Verify number density, orphan/stripping limits, GAB bias shift, and HDF5 I/O."""
    cat, _ = generate_synthetic_catalog(
        box_size=100.0, n_halos=3000, n_dm=15000, cosmology=PLANCK_2305, seed=21
    )

    # HDF5 round-trip
    h5_path = tmp_path / "cat.h5"
    cat.save_hdf5(h5_path)
    cat2 = SubhaloCatalog.load_hdf5(h5_path)
    assert np.allclose(cat2.pos, cat.pos)
    assert np.allclose(cat2.b1, cat.b1)
    assert cat2.cosmology.name == cat.cosmology.name

    model = SHAMeModel(cat2)
    n_target = 1.5e-3  # 1500 galaxies

    # 1. Orphan limits
    p_no_orp = SHAMeParams(0.5, -10.0, 0.0, 0.0, 100.0)
    p_all_orp = SHAMeParams(0.5, 6.0, 0.0, 0.0, 100.0)
    g_no_orp = model.populate(p_no_orp, n_target, rng=np.random.default_rng(1))
    g_all_orp = model.populate(p_all_orp, n_target, rng=np.random.default_rng(1))
    assert g_no_orp.size == int(round(n_target * cat.box_volume))
    assert g_no_orp.orphan_fraction == 0.0
    assert g_all_orp.orphan_fraction > 0.0

    # 2. Satellite attenuation beta_lum_tdyn = 0 removes all satellites (since t_infall > 0)
    p_no_sat = SHAMeParams(0.5, 6.0, 0.0, 0.0, 0.0)
    g_no_sat = model.populate(p_no_sat, n_target, rng=np.random.default_rng(1))
    assert g_no_sat.satellite_fraction == 0.0

    # 3. Assembly bias f_k shifts mean individual bias monotonically while conserving f_sat
    p_neg = SHAMeParams(0.8, 0.0, -0.5, 0.0, 6.0)
    p_zero = SHAMeParams(0.8, 0.0, 0.0, 0.0, 6.0)
    p_pos = SHAMeParams(0.8, 0.0, 0.5, 0.0, 6.0)
    g_neg = model.populate(p_neg, n_target, rng=np.random.default_rng(5))
    g_zero = model.populate(p_zero, n_target, rng=np.random.default_rng(5))
    g_pos = model.populate(p_pos, n_target, rng=np.random.default_rng(5))

    assert np.mean(g_neg.b1) < np.mean(g_zero.b1) < np.mean(g_pos.b1)
    # Satellite fraction strictly conserved by swapping (with identical scatter seed)
    assert np.isclose(g_neg.satellite_fraction, g_pos.satellite_fraction, atol=1e-12)

    # 4. Zero-scatter limit: f_k has minimal effect when sigma_lum == 0 (arXiv:2305.09637 Sec. 2.1)
    g_z0_neg = model.populate(SHAMeParams(0.0, 0.0, -0.5, 0.0, 6.0), n_target, rng=np.random.default_rng(8))
    g_z0_pos = model.populate(SHAMeParams(0.0, 0.0, 0.5, 0.0, 6.0), n_target, rng=np.random.default_rng(8))
    shift_zero = abs(np.mean(g_z0_pos.b1) - np.mean(g_z0_neg.b1))
    shift_scat = abs(np.mean(g_pos.b1) - np.mean(g_neg.b1))
    assert shift_zero < 0.25 * shift_scat
