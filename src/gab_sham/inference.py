"""Bayesian MCMC (emcee), Particle Swarm Optimization (PSO), and lensing-is-low metrics.

Implements Sec. 3.3 and Sec. 5 of Contreras, Chaves-Montero & Angulo (2023, arXiv:2305.09637):
- Flat prior over the 5D SHAMe parameter cube (with optional fixed parameters for f_k=0 ablations)
- Gaussian likelihood ln L = -chi^2 / 2 with full covariance or diagonal observational errors
- Vectorized `emcee` affine-invariant ensemble sampler + top 3.7% highest-likelihood 5D 1-sigma envelope
- Particle Swarm Optimization (PSO) for rapid best-fit search (TNG300 validation)
- Lensing-is-low consistency amplitude A (Eq. 11 of arXiv:2305.09637)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import emcee
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .emulator import SHAMeEmulatorSuite
from .shame import BOSS_2305_BOUNDS


@dataclass
class ObservationData:
    """Observed (or mock) GC and GGL summary vectors and uncertainties."""

    rp_centers: np.ndarray
    observables: dict[str, np.ndarray]  # e.g. {'wp': ..., 'delta_sigma': ...}
    errors: dict[str, np.ndarray] | None = None  # diagonal 1-sigma errors per stat
    covariance: np.ndarray | None = None  # full covariance matching stat_order
    stat_order: tuple[str, ...] = ("wp", "delta_sigma")
    s_centers: np.ndarray | None = None


class SHAMeLikelihood:
    """Gaussian chi^2 likelihood connecting SHAMeEmulatorSuite predictions to observations."""

    def __init__(
        self,
        emulator: SHAMeEmulatorSuite,
        observation: ObservationData,
        stats: tuple[str, ...] = ("wp", "delta_sigma"),
        bounds: np.ndarray | None = None,
        r_min_by_stat: dict[str, float] | None = None,
        r_max_by_stat: dict[str, float] | None = None,
        fixed_params: dict[int, float] | None = None,
    ) -> None:
        self.emulator = emulator
        self.observation = observation
        self.stats = tuple(stats)
        self.full_bounds = np.asarray(
            emulator.bounds if bounds is None else bounds, dtype=np.float64
        )
        self.fixed_params = {} if fixed_params is None else {int(k): float(v) for k, v in fixed_params.items()}
        self.free_indices = np.array(
            [i for i in range(self.full_bounds.shape[0]) if i not in self.fixed_params],
            dtype=np.int64,
        )
        self.bounds = self.full_bounds[self.free_indices]
        self.ndim = len(self.free_indices)

        r_min_map = {"delta_sigma": 0.6} if r_min_by_stat is None else dict(r_min_by_stat)
        r_max_map = {} if r_max_by_stat is None else dict(r_max_by_stat)

        # Build per-statistic radial masks and concatenated target vector
        self.masks: dict[str, np.ndarray] = {}
        data_chunks: list[np.ndarray] = []
        err_chunks: list[np.ndarray] = []
        full_cov_indices: list[np.ndarray] = []

        # Track offsets in observation.stat_order if a full covariance matrix is supplied
        offset_map: dict[str, int] = {}
        cur = 0
        for s_name in observation.stat_order:
            if s_name in observation.observables:
                offset_map[s_name] = cur
                cur += len(observation.observables[s_name])

        for s_name in self.stats:
            if s_name not in observation.observables:
                raise KeyError(f"Statistic '{s_name}' missing from ObservationData.")
            if s_name not in emulator.emulators:
                raise KeyError(f"Statistic '{s_name}' missing from SHAMeEmulatorSuite.")
            r_grid = (
                observation.s_centers
                if (s_name in ("xi0", "xi2", "xi4") and observation.s_centers is not None)
                else observation.rp_centers
            )
            r_min = r_min_map.get(s_name, -np.inf)
            r_max = r_max_map.get(s_name, np.inf)
            mask = (r_grid >= r_min) & (r_grid <= r_max)
            if not np.any(mask):
                raise ValueError(f"Scale cuts [{r_min}, {r_max}] left zero bins for '{s_name}'.")
            self.masks[s_name] = mask
            data_chunks.append(np.asarray(observation.observables[s_name], dtype=np.float64)[mask])
            if observation.covariance is not None:
                base = offset_map[s_name]
                full_cov_indices.append(base + np.where(mask)[0])
            else:
                if observation.errors is None or s_name not in observation.errors:
                    raise ValueError(f"Provide either covariance or errors['{s_name}'].")
                err_chunks.append(np.asarray(observation.errors[s_name], dtype=np.float64)[mask])

        self.y_obs = np.concatenate(data_chunks)
        self.n_data = len(self.y_obs)

        if observation.covariance is not None:
            idx = np.concatenate(full_cov_indices)
            self.cov = np.asarray(observation.covariance, dtype=np.float64)[np.ix_(idx, idx)]
            self._cho = cho_factor(self.cov)
            self._inv_var: np.ndarray | None = None
        else:
            sigma = np.concatenate(err_chunks)
            if np.any(sigma <= 0.0):
                raise ValueError("Observational errors must be strictly positive.")
            self.cov = np.diag(sigma**2)
            self._cho = None
            self._inv_var = 1.0 / (sigma**2)

    def expand_params(self, theta_free: np.ndarray) -> np.ndarray:
        """Expand free parameter vector(s) into full 5D SHAMe parameter vector(s)."""
        arr = np.asarray(theta_free, dtype=np.float64)
        single = arr.ndim == 1
        x = arr[None, :] if single else arr
        full = np.empty((len(x), self.full_bounds.shape[0]), dtype=np.float64)
        for k, v in self.fixed_params.items():
            full[:, k] = v
        full[:, self.free_indices] = x
        return full[0] if single else full

    def in_prior(self, theta_free: np.ndarray) -> np.ndarray:
        arr = np.asarray(theta_free, dtype=np.float64)
        single = arr.ndim == 1
        x = arr[None, :] if single else arr
        inside = np.all((x >= self.bounds[None, :, 0]) & (x <= self.bounds[None, :, 1]), axis=1)
        return bool(inside[0]) if single else inside

    def predict_vector(self, theta_free: np.ndarray) -> np.ndarray:
        """Predict concatenated masked model vector(s) for free parameter vector(s)."""
        full = self.expand_params(theta_free)
        single = full.ndim == 1
        batch = full[None, :] if single else full
        preds = self.emulator.predict(batch, stats=self.stats)
        chunks = [preds[s][:, self.masks[s]] for s in self.stats]
        vec = np.concatenate(chunks, axis=1)
        return vec[0] if single else vec

    def chi2(self, theta_free: np.ndarray) -> np.ndarray | float:
        """Evaluate chi^2 for a single parameter vector (D,) or batch (N, D)."""
        arr = np.asarray(theta_free, dtype=np.float64)
        single = arr.ndim == 1
        x = arr[None, :] if single else arr
        y_mod = self.predict_vector(x)
        diff = self.y_obs[None, :] - y_mod  # (N, N_data)
        if self._inv_var is not None:
            c2 = np.sum((diff**2) * self._inv_var[None, :], axis=1)
        else:
            assert self._cho is not None
            solved = cho_solve(self._cho, diff.T).T
            c2 = np.sum(diff * solved, axis=1)
        return float(c2[0]) if single else c2

    def log_prob_batch(self, theta_free: np.ndarray) -> np.ndarray:
        """Vectorized log-posterior for `emcee.EnsembleSampler(..., vectorize=True)`."""
        x = np.asarray(theta_free, dtype=np.float64)
        if x.ndim == 1:
            if not self.in_prior(x):
                return np.array(-np.inf)
            return np.array(-0.5 * float(self.chi2(x)))

        out = np.full(len(x), -np.inf, dtype=np.float64)
        valid = self.in_prior(x)
        if np.any(valid):
            out[valid] = -0.5 * np.asarray(self.chi2(x[valid]), dtype=np.float64)
        return out


@dataclass
class MCMCResult:
    """Results of an emcee SHAMe posterior sampling run."""

    samples_free: np.ndarray  # (N_post, D_free)
    samples_full: np.ndarray  # (N_post, 5)
    log_prob: np.ndarray  # (N_post,)
    best_fit_full: np.ndarray  # (5,)
    best_chi2: float
    dof: int
    acceptance_fraction: float

    def top_likelihood_samples(self, fraction: float = 0.037) -> np.ndarray:
        """Return the top `fraction` highest-likelihood full 5D samples.

        Matches arXiv:2305.09637 Sec. 3.3: top 3.7% equals the 1-sigma volume
        inside a 5D Gaussian (chi2_5.cdf(1) = 0.03743).
        """
        n_keep = max(1, int(np.ceil(fraction * len(self.log_prob))))
        idx = np.argsort(self.log_prob)[-n_keep:]
        return self.samples_full[idx]

    def summary_percentiles(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (16th, 50th, 84th) percentiles for each of the 5 SHAMe parameters."""
        q16, q50, q84 = np.percentile(self.samples_full, [16.0, 50.0, 84.0], axis=0)
        return q16, q50, q84


def run_mcmc(
    likelihood: SHAMeLikelihood,
    n_walkers: int = 64,
    n_steps: int = 1000,
    n_burnin: int = 200,
    thin: int = 1,
    init_center: np.ndarray | None = None,
    init_spread: float = 0.15,
    seed: int = 42,
) -> MCMCResult:
    """Run vectorized `emcee` MCMC over the SHAMe parameter space."""
    ndim = likelihood.ndim
    if n_walkers < 2 * ndim:
        raise ValueError(f"n_walkers ({n_walkers}) must be >= 2 * ndim ({2 * ndim}).")

    rng = np.random.default_rng(seed)
    lo = likelihood.bounds[:, 0]
    hi = likelihood.bounds[:, 1]
    span = hi - lo

    if init_center is None:
        p0 = rng.uniform(lo + 0.05 * span, hi - 0.05 * span, size=(n_walkers, ndim))
    else:
        c = np.asarray(init_center, dtype=np.float64)
        p0 = c[None, :] + rng.normal(0.0, init_spread * span[None, :], size=(n_walkers, ndim))
        p0 = np.clip(p0, lo + 1e-6 * span, hi - 1e-6 * span)

    sampler = emcee.EnsembleSampler(
        nwalkers=n_walkers,
        ndim=ndim,
        log_prob_fn=likelihood.log_prob_batch,
        vectorize=True,
    )
    # Seed emcee deterministically via State
    rstate = np.random.RandomState(seed)
    init_state = emcee.State(p0, random_state=rstate.get_state())
    sampler.run_mcmc(init_state, n_steps, progress=False)

    flat_free = sampler.get_chain(discard=n_burnin, thin=thin, flat=True)
    flat_lp = sampler.get_log_prob(discard=n_burnin, thin=thin, flat=True)
    finite = np.isfinite(flat_lp)
    flat_free = flat_free[finite]
    flat_lp = flat_lp[finite]
    flat_full = likelihood.expand_params(flat_free)

    best_idx = int(np.argmax(flat_lp))
    best_full = flat_full[best_idx].copy()
    best_chi2 = float(-2.0 * flat_lp[best_idx])
    dof = max(1, likelihood.n_data - ndim)

    return MCMCResult(
        samples_free=flat_free,
        samples_full=flat_full,
        log_prob=flat_lp,
        best_fit_full=best_full,
        best_chi2=best_chi2,
        dof=dof,
        acceptance_fraction=float(np.mean(sampler.acceptance_fraction)),
    )


@dataclass
class PSOResult:
    """Results of Particle Swarm Optimization (matching PSOBACCO usage in arXiv:2305.09637)."""

    best_fit_free: np.ndarray
    best_fit_full: np.ndarray
    best_chi2: float
    history_chi2: np.ndarray


def run_pso(
    likelihood: SHAMeLikelihood,
    n_particles: int = 48,
    n_iterations: int = 120,
    inertia: float = 0.72,
    c1: float = 1.49,
    c2: float = 1.49,
    seed: int = 42,
    objective_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> PSOResult:
    """Vectorized inertia-weighted Particle Swarm Optimizer for chi^2 minimization."""
    rng = np.random.default_rng(seed)
    lo = likelihood.bounds[:, 0]
    hi = likelihood.bounds[:, 1]
    span = hi - lo
    ndim = likelihood.ndim

    pos = rng.uniform(lo, hi, size=(n_particles, ndim))
    vel = rng.uniform(-0.2 * span, 0.2 * span, size=(n_particles, ndim))

    def _eval(x: np.ndarray) -> np.ndarray:
        if objective_fn is not None:
            return np.asarray(objective_fn(x), dtype=np.float64)
        return np.asarray(likelihood.chi2(x), dtype=np.float64)

    vals = _eval(pos)
    pbest_pos = pos.copy()
    pbest_val = vals.copy()

    g_idx = int(np.argmin(pbest_val))
    gbest_pos = pbest_pos[g_idx].copy()
    gbest_val = float(pbest_val[g_idx])

    history = np.empty(n_iterations, dtype=np.float64)
    for it in range(n_iterations):
        r1 = rng.uniform(size=(n_particles, ndim))
        r2 = rng.uniform(size=(n_particles, ndim))
        vel = (
            inertia * vel
            + c1 * r1 * (pbest_pos - pos)
            + c2 * r2 * (gbest_pos[None, :] - pos)
        )
        # Clamp velocity to avoid boundary oscillations
        vel = np.clip(vel, -0.5 * span[None, :], 0.5 * span[None, :])
        pos = np.clip(pos + vel, lo[None, :], hi[None, :])

        vals = _eval(pos)
        improved = vals < pbest_val
        pbest_pos[improved] = pos[improved]
        pbest_val[improved] = vals[improved]

        cur_best = int(np.argmin(pbest_val))
        if pbest_val[cur_best] < gbest_val:
            gbest_val = float(pbest_val[cur_best])
            gbest_pos = pbest_pos[cur_best].copy()
        history[it] = gbest_val

    return PSOResult(
        best_fit_free=gbest_pos,
        best_fit_full=likelihood.expand_params(gbest_pos),
        best_chi2=gbest_val,
        history_chi2=history,
    )


def compute_lensing_ratio_a(
    ds_obs: np.ndarray,
    ds_err: np.ndarray,
    ds_model: np.ndarray,
    r_centers: np.ndarray | None = None,
    r_min: float = 0.6,
) -> tuple[float, float, float]:
    """Compute the lensing-is-low consistency amplitude A (Eq. 11 of arXiv:2305.09637).

        A = [ sum_i sigma_i^{-2} * (DeltaSigma_obs(r_i) / DeltaSigma_model(r_i)) ]
            / [ sum_i sigma_i^{-2} ]

    where sigma_i = ds_err(r_i) / |ds_model(r_i)| is the uncertainty on the ratio.

    Returns
    -------
    a_weighted : float
        Inverse-variance weighted average lensing ratio A.
    sigma_a : float
        Weighted uncertainty on A (combining inverse-variance error & weighted scatter).
    a_unweighted : float
        Unweighted arithmetic mean of the lensing ratio across fitted bins.
    """
    obs = np.asarray(ds_obs, dtype=np.float64)
    err = np.asarray(ds_err, dtype=np.float64)
    mod = np.asarray(ds_model, dtype=np.float64)
    if r_centers is not None:
        mask = np.asarray(r_centers, dtype=np.float64) >= r_min
        obs, err, mod = obs[mask], err[mask], mod[mask]
    if len(obs) == 0:
        raise ValueError("No radial bins above r_min for lensing ratio A.")

    ratio = obs / mod
    sigma_ratio = err / np.abs(mod)
    weights = 1.0 / (sigma_ratio**2)
    w_sum = float(np.sum(weights))
    a_weighted = float(np.sum(weights * ratio) / w_sum)
    # Formal inverse-variance standard error & weighted standard deviation (arXiv:2305.09637 Sec. 5)
    weighted_var = float(np.sum(weights * (ratio - a_weighted) ** 2) / w_sum)
    sigma_a = float(np.sqrt(max(weighted_var, 1.0 / w_sum)))
    a_unweighted = float(np.mean(ratio))
    return a_weighted, sigma_a, a_unweighted
