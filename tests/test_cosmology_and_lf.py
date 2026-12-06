"""Tier 1 tests: Cosmology presets (arXiv:2305.09637 Table 1) & Blanton+2001 Schechter LF."""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad

from gab_sham import (
    BLANTON_2001_R_BAND,
    BOSS_SAMPLES,
    LOW_S8_2305,
    PLANCK_2305,
    TNG300_PLANCK15,
    TabulatedPropertyFunction,
)


def test_2305_cosmology_table1() -> None:
    """Verify Table 1 of arXiv:2305.09637: Planck (S8=0.823) and Low S8 (S8=0.760)."""
    assert np.isclose(PLANCK_2305.s8, 0.823, atol=1e-3)
    assert np.isclose(LOW_S8_2305.s8, 0.760, atol=1e-3)
    # TNG300 dynamical time at z=0: 0.1 / H_0 ~ 1.44 Gyr (arXiv:2211.11745 Sec. 2.3)
    assert np.isclose(TNG300_PLANCK15.t_dyn_gyr(0.0), 1.443, atol=0.01)
    assert BOSS_SAMPLES["LOWZ_L2"].z_eff == 0.364
    assert np.isclose(BOSS_SAMPLES["LOWZ_L2"].number_density, 3.26e-4)
    assert np.isclose(BOSS_SAMPLES["CMASS_C2"].number_density, 3.01e-4)


def test_blanton2001_schechter_quadrature_and_inversion() -> None:
    """Verify Blanton+2001 cumulative LF matches scipy.integrate.quad and round-trips."""
    lf = BLANTON_2001_R_BAND
    test_mags = np.array([-22.5, -21.5, -20.83, -19.5, -18.0])

    n_quad = np.array([quad(lf.phi, -30.0, float(m), epsrel=1e-10)[0] for m in test_mags])
    n_grid = lf.cumulative_number_density(test_mags)
    assert np.allclose(n_grid, n_quad, rtol=1e-4)

    # Round-trip inversion: M(n(<M)) == M
    m_rec = lf.magnitude_from_number_density(n_grid)
    assert np.allclose(m_rec, test_mags, atol=1e-4)
    # Strictly monotonic: fainter (larger M) => higher cumulative number density
    assert np.all(np.diff(n_grid) > 0.0)


def test_tabulated_property_function_both_conventions() -> None:
    """Verify empirical LF (magnitudes) and SMF (log M_*) inversion."""
    rng = np.random.default_rng(7)
    box_vol = 100.0**3
    m_r = rng.normal(-20.0, 1.0, size=5000)
    tf_mag = TabulatedPropertyFunction.from_sample(m_r, box_vol, higher_is_brighter=False)
    n_probe = np.array([1e-5, 1e-4, 1e-3])
    m_vals = tf_mag.value_from_number_density(n_probe)
    # Higher density => fainter (less negative magnitude)
    assert np.all(np.diff(m_vals) > 0.0)

    log_mstar = rng.normal(10.5, 0.5, size=5000)
    tf_sm = TabulatedPropertyFunction.from_sample(log_mstar, box_vol, higher_is_brighter=True)
    sm_vals = tf_sm.value_from_number_density(n_probe)
    # Higher density => lower stellar mass threshold
    assert np.all(np.diff(sm_vals) < 0.0)
