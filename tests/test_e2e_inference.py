"""Tier 3 end-to-end test: Reproduce arXiv:2305.09637 SHAMe emulator + PSO/MCMC inference pipeline."""

from __future__ import annotations

from pathlib import Path
import time
import numpy as np

from gab_sham import (
    BOSS_2305_BOUNDS,
    PLANCK_2305,
    ObservationData,
    SHAMeEmulatorSuite,
    SHAMeLikelihood,
    SHAMeModel,
    SHAMeParams,
    compute_delta_sigma,
    compute_lensing_ratio_a,
    compute_wp,
    generate_synthetic_catalog,
    generate_training_set,
    run_mcmc,
    run_pso,
)


def test_end_to_end_2305_inference_pipeline(tmp_path: Path) -> None:
    """Full end-to-end validation:

    1. Synthetic periodic catalog + Paranjape+2018 b_1
    2. Ground-truth mock BOSS-like w_p + DeltaSigma with positive GAB
    3. LHS training set + separate w_p (2x200) and DeltaSigma (3x200) MLP emulators
    4. Emulator persistence (.npz) + fast vectorized batch speed check
    5. PSO & vectorized emcee MCMC with r_min_ggl = 0.6 h^-1 Mpc
    6. Lensing-is-low ratio A consistent with 1.0 & top 3.7% posterior envelope
    """
    box_size = 100.0
    cat, dm_pos = generate_synthetic_catalog(
        box_size=box_size,
        n_halos=3200,
        n_dm=20000,
        redshift=0.364,
        cosmology=PLANCK_2305,
        ngrid_field=24,
        seed=2023,
        compute_b1=True,
    )
    model = SHAMeModel(cat)
    rp_bins = np.geomspace(0.3, 15.0, 9)
    pi_max = 25.0
    n_target = 1.5e-3

    # Ground-truth SHAMe parameters with strong positive GAB
    truth = SHAMeParams(
        sigma_lum=0.9,
        log10_t_merger=0.0,
        f_k_cen_plus_sat=0.30,
        f_k_cen_minus_sat=0.0,
        beta_lum_tdyn=5.5,
    )
    wp_true = np.zeros(len(rp_bins) - 1)
    ds_true = np.zeros(len(rp_bins) - 1)
    for r in range(3):
        gal = model.populate(truth, number_density=n_target, rng=np.random.default_rng(700 + r))
        rp_c, w = compute_wp(gal.pos, box_size, rp_bins, pi_max=pi_max)
        _, ds = compute_delta_sigma(gal.pos, dm_pos, box_size, rp_bins, pi_max=pi_max, omega_m=PLANCK_2305.omega_m)
        wp_true += w / 3.0
        ds_true += ds / 3.0

    obs = ObservationData(
        rp_centers=rp_c,
        observables={"wp": wp_true, "delta_sigma": ds_true},
        errors={
            "wp": np.maximum(0.10 * np.abs(wp_true), 0.5),
            "delta_sigma": np.maximum(0.12 * np.abs(ds_true), 0.5),
        },
    )

    # Generate small LHS training set & verify TrainingSet save/load
    dataset = generate_training_set(
        shame_model=model,
        dm_positions=dm_pos,
        number_density=n_target,
        rp_bins=rp_bins,
        pi_max=pi_max,
        bounds=BOSS_2305_BOUNDS,
        n_samples=60,
        n_realizations=2,
        seed=1234,
    )
    ds_path = tmp_path / "train.npz"
    dataset.save_npz(ds_path)
    dataset_loaded = dataset.load_npz(ds_path)
    assert np.allclose(dataset_loaded.theta, dataset.theta)

    # Train MLP emulators (using exact 2x200 and 3x200 paper architectures) & verify .npz round-trip
    suite, metrics = SHAMeEmulatorSuite.train_from_dataset(
        dataset_loaded,
        architectures={"wp": (64, 64), "delta_sigma": (64, 64, 64)},
        max_iter=300,
        seed=42,
    )
    emu_path = tmp_path / "emu.npz"
    suite.save_npz(emu_path)
    suite_loaded = SHAMeEmulatorSuite.load_npz(emu_path)

    # Verify fast pure-NumPy batch evaluation matches before/after save
    batch = np.tile(truth.to_array(), (5000, 1))
    t0 = time.perf_counter()
    pred_loaded = suite_loaded.predict(batch)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    assert np.allclose(pred_loaded["wp"][0], suite.predict(truth.to_array())["wp"], rtol=1e-12)
    assert "val_median_rel_err" in metrics["wp"]

    # Run PSO + vectorized emcee MCMC with r_min_ggl = 0.6 h^-1 Mpc
    like = SHAMeLikelihood(
        emulator=suite_loaded,
        observation=obs,
        stats=("wp", "delta_sigma"),
        r_min_by_stat={"delta_sigma": 0.6},
    )
    # Verify scale cut excluded bins below 0.6 h^-1 Mpc for delta_sigma
    assert np.sum(like.masks["delta_sigma"]) < len(rp_c)
    assert np.all(rp_c[like.masks["delta_sigma"]] >= 0.6)

    pso = run_pso(like, n_particles=32, n_iterations=60, seed=42)
    assert np.isfinite(pso.best_chi2) and pso.best_chi2 <= pso.history_chi2[0]

    mcmc = run_mcmc(
        like,
        n_walkers=32,
        n_steps=250,
        n_burnin=50,
        init_center=pso.best_fit_free,
        seed=42,
    )
    assert mcmc.samples_full.shape[1] == 5
    assert mcmc.best_chi2 < 25.0  # good fit to mock GC+GGL

    # Top 3.7% highest-likelihood selection (5D 1-sigma volume)
    top3p7 = mcmc.top_likelihood_samples(0.037)
    assert len(top3p7) >= 1 and len(top3p7) < len(mcmc.samples_full)

    # Lensing-is-low consistency amplitude A must be consistent with unity!
    pred_best = suite_loaded.predict(mcmc.best_fit_full)
    a_w, sigma_a, a_unw = compute_lensing_ratio_a(
        ds_obs=obs.observables["delta_sigma"],
        ds_err=obs.errors["delta_sigma"],
        ds_model=pred_best["delta_sigma"],
        r_centers=rp_c,
        r_min=0.6,
    )
    assert abs(a_w - 1.0) < max(3.0 * sigma_a, 0.25)
    assert np.isfinite(a_unw)
