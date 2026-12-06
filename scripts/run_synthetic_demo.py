#!/usr/bin/env python3
"""Self-contained end-to-end synthetic demonstration of the arXiv:2305.09637 SHAMe workflow.

Runs all stages on a fast periodic synthetic box:
1. Generate synthetic Planck-like subhalo + DM box & compute Paranjape+2018 b_1
2. Generate ground-truth mock BOSS-like w_p + DeltaSigma with positive galaxy assembly bias
3. Build LHS training set & train separate w_p (2x200) and DeltaSigma (3x200) MLP emulators
4. Run PSO + vectorized emcee MCMC (joint GC+GGL, GC-only, and f_k=0 ablation)
5. Evaluate Lensing-is-Low amplitude A, Croton+2007 galaxy assembly bias, and Zheng+2005 HOD
"""

from __future__ import annotations

import numpy as np

from gab_sham import (
    BOSS_2305_BOUNDS,
    PLANCK_2305,
    SHAME_PARAM_NAMES,
    SHAMeEmulatorSuite,
    SHAMeLikelihood,
    SHAMeModel,
    SHAMeParams,
    ObservationData,
    compute_delta_sigma,
    compute_lensing_ratio_a,
    compute_wp,
    fit_zheng05_hod,
    generate_synthetic_catalog,
    generate_training_set,
    measure_galaxy_assembly_bias,
    measure_hod,
    run_mcmc,
    run_pso,
)


def main() -> None:
    print("=== 1. Generating synthetic periodic Planck subhalo + DM catalog ===")
    box_size = 120.0
    cat, dm_pos = generate_synthetic_catalog(
        box_size=box_size,
        n_halos=5000,
        n_dm=40000,
        redshift=0.364,
        cosmology=PLANCK_2305,
        ngrid_field=32,
        seed=101,
        compute_b1=True,
    )
    model = SHAMeModel(cat)
    rp_bins = np.geomspace(0.2, 20.0, 11)
    pi_max = 30.0
    n_target = 1.2e-3  # ~2074 galaxies in 120^3 box

    truth = SHAMeParams(
        sigma_lum=0.85,
        log10_t_merger=-0.1,
        f_k_cen_plus_sat=0.30,
        f_k_cen_minus_sat=0.05,
        beta_lum_tdyn=5.0,
    )
    print("Ground truth SHAMe params:", dict(zip(SHAME_PARAM_NAMES, truth.to_array().tolist())))

    # Average over 4 realizations to create low-noise mock target observations
    wp_t = np.zeros(len(rp_bins) - 1)
    ds_t = np.zeros(len(rp_bins) - 1)
    for r in range(4):
        gal_r = model.populate(truth, number_density=n_target, rng=np.random.default_rng(500 + r))
        rp_c, w = compute_wp(gal_r.pos, box_size, rp_bins, pi_max=pi_max)
        _, ds = compute_delta_sigma(gal_r.pos, dm_pos, box_size, rp_bins, pi_max=pi_max, omega_m=PLANCK_2305.omega_m)
        wp_t += w / 4.0
        ds_t += ds / 4.0

    obs = ObservationData(
        rp_centers=rp_c,
        observables={"wp": wp_t, "delta_sigma": ds_t},
        errors={
            "wp": np.maximum(0.08 * np.abs(wp_t), 0.5),
            "delta_sigma": np.maximum(0.10 * np.abs(ds_t), 0.5),
        },
    )

    print("=== 2. Generating LHS training set (120 samples x 2 realizations) ===")
    dataset = generate_training_set(
        shame_model=model,
        dm_positions=dm_pos,
        number_density=n_target,
        rp_bins=rp_bins,
        pi_max=pi_max,
        bounds=BOSS_2305_BOUNDS,
        n_samples=120,
        n_realizations=2,
        seed=202,
    )

    print("=== 3. Training w_p (2x200) and DeltaSigma (3x200) MLP emulators ===")
    suite, metrics = SHAMeEmulatorSuite.train_from_dataset(dataset, max_iter=400, seed=303)
    for k, m in metrics.items():
        print(f"  {k}: median rel err = {100.0 * m['val_median_rel_err']:.2f}%")

    print("=== 4. Running PSO + emcee MCMC (r_min_ggl = 0.6 h^-1 Mpc) ===")
    like_joint = SHAMeLikelihood(suite, obs, stats=("wp", "delta_sigma"), r_min_by_stat={"delta_sigma": 0.6})
    pso = run_pso(like_joint, n_particles=40, n_iterations=100, seed=404)
    mcmc = run_mcmc(like_joint, n_walkers=64, n_steps=800, n_burnin=200, init_center=pso.best_fit_free, seed=404)

    like_nogab = SHAMeLikelihood(
        suite, obs, stats=("wp", "delta_sigma"), r_min_by_stat={"delta_sigma": 0.6}, fixed_params={2: 0.0, 3: 0.0}
    )
    pso_nogab = run_pso(like_nogab, n_particles=40, n_iterations=100, seed=404)

    pred_best = suite.predict(mcmc.best_fit_full)
    a_w, a_err, a_unw = compute_lensing_ratio_a(
        obs.observables["delta_sigma"], obs.errors["delta_sigma"], pred_best["delta_sigma"], rp_c, r_min=0.6
    )
    print(f"  Joint SHAMe best chi^2 = {mcmc.best_chi2:.2f} (dof={mcmc.dof}), A = {a_w:.3f} +/- {a_err:.3f}")
    print(f"  No-extra-GAB (f_k=0) best chi^2 = {pso_nogab.best_chi2:.2f}")

    print("=== 5. Post-inference Croton+2007 GAB & Zheng+2005 HOD diagnostics ===")
    gal_best = model.populate(SHAMeParams.from_array(mcmc.best_fit_full), n_target, rng=np.random.default_rng(707))
    r_bins_gab = np.geomspace(1.0, 20.0, 8)
    r_c_gab, gab_ratio, _, _ = measure_galaxy_assembly_bias(gal_best, cat, r_bins_gab, n_shuffles=5, seed=707)
    print(f"  Mean large-scale GAB xi/xi_shuf (r > 3 h^-1 Mpc) = {np.nanmean(gab_ratio[r_c_gab > 3.0]):.3f}")

    hod = measure_hod(gal_best, cat, log_m_bins=np.linspace(11.8, 14.6, 15))
    zheng = fit_zheng05_hod(hod.log_m_centers, hod.n_cen, hod.n_sat, min_halos_mask=hod.n_halos >= 5)
    print(f"  Zheng+2005 HOD fit: {zheng}")


if __name__ == "__main__":
    main()
