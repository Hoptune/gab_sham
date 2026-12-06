#!/usr/bin/env python3
"""Stage 3 CLI: Reproduce arXiv:2305.09637 MCMC/PSO inference & diagnostics on BOSS data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from gab_sham import (
    ObservationData,
    SHAME_PARAM_NAMES,
    SHAMeEmulatorSuite,
    SHAMeLikelihood,
    compute_lensing_ratio_a,
    run_mcmc,
    run_pso,
)


def load_boss_npz(path: Path) -> ObservationData:
    raw = np.load(path, allow_pickle=False)
    obs = {"wp": raw["wp"], "delta_sigma": raw["delta_sigma"]}
    errs = {"wp": raw["wp_err"], "delta_sigma": raw["delta_sigma_err"]}
    cov = raw["covariance"] if "covariance" in raw else None
    return ObservationData(
        rp_centers=raw["rp_centers"],
        observables=obs,
        errors=errs if cov is None else None,
        covariance=cov,
        stat_order=("wp", "delta_sigma"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SHAMe BOSS GC+GGL inference (arXiv:2305.09637).")
    parser.add_argument("--emulator", type=Path, required=True, help="Trained SHAMeEmulatorSuite .npz.")
    parser.add_argument("--obs", type=Path, required=True, help="Observed BOSS GC+GGL .npz file.")
    parser.add_argument("--output", type=Path, required=True, help="Output posterior .npz/.json prefix.")
    parser.add_argument("--mode", choices=["gc_ggl", "gc_only"], default="gc_ggl")
    parser.add_argument("--fix-gab-zero", action="store_true", help="Fix f_{k,cen+sat}=f_{k,cen-sat}=0 (Fig. 6).")
    parser.add_argument("--r-min-ggl", type=float, default=0.6, help="Minimum GGL scale [h^-1 Mpc].")
    parser.add_argument("--n-walkers", type=int, default=1000, help="emcee walkers (1000 in 2305.09637).")
    parser.add_argument("--n-steps", type=int, default=20000, help="emcee steps (20000 in 2305.09637).")
    parser.add_argument("--n-burnin", type=int, default=1000, help="emcee burn-in (1000 in 2305.09637).")
    parser.add_argument("--run-pso-first", action="store_true", help="Initialize MCMC near PSO optimum.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    suite = SHAMeEmulatorSuite.load_npz(args.emulator)
    obs = load_boss_npz(args.obs)
    stats = ("wp", "delta_sigma") if args.mode == "gc_ggl" else ("wp",)
    fixed = {2: 0.0, 3: 0.0} if args.fix_gab_zero else None

    like = SHAMeLikelihood(
        emulator=suite,
        observation=obs,
        stats=stats,
        r_min_by_stat={"delta_sigma": args.r_min_ggl},
        fixed_params=fixed,
    )

    init_center = None
    if args.run_pso_first:
        pso = run_pso(like, seed=args.seed)
        init_center = pso.best_fit_free
        print(f"PSO best chi^2 = {pso.best_chi2:.3f}")

    res = run_mcmc(
        likelihood=like,
        n_walkers=args.n_walkers,
        n_steps=args.n_steps,
        n_burnin=args.n_burnin,
        init_center=init_center,
        seed=args.seed,
    )

    preds = suite.predict(res.best_fit_full)
    a_w, a_err, a_unw = compute_lensing_ratio_a(
        ds_obs=obs.observables["delta_sigma"],
        ds_err=obs.errors["delta_sigma"] if obs.errors is not None else np.sqrt(np.diag(obs.covariance))[-len(obs.rp_centers):],
        ds_model=preds["delta_sigma"],
        r_centers=obs.rp_centers,
        r_min=args.r_min_ggl,
    )

    q16, q50, q84 = res.summary_percentiles()
    summary = {
        "mode": args.mode,
        "fix_gab_zero": args.fix_gab_zero,
        "best_chi2": res.best_chi2,
        "dof": res.dof,
        "acceptance_fraction": res.acceptance_fraction,
        "lensing_ratio_A_weighted": a_w,
        "lensing_ratio_A_err": a_err,
        "lensing_ratio_A_unweighted": a_unw,
        "best_fit": dict(zip(SHAME_PARAM_NAMES, res.best_fit_full.tolist())),
        "median": dict(zip(SHAME_PARAM_NAMES, q50.tolist())),
        "p16": dict(zip(SHAME_PARAM_NAMES, q16.tolist())),
        "p84": dict(zip(SHAME_PARAM_NAMES, q84.tolist())),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        samples_full=res.samples_full,
        log_prob=res.log_prob,
        top3p7_samples=res.top_likelihood_samples(0.037),
        best_fit_full=res.best_fit_full,
        pred_wp=preds["wp"],
        pred_delta_sigma=preds["delta_sigma"],
    )
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
