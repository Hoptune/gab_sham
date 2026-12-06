"""Neural-network emulators for SHAMe galaxy clustering and galaxy-galaxy lensing.

Reproduces the emulator architecture of arXiv:2211.11745 (Sec. 3.3) & arXiv:2305.09637 (Sec. 3.2):
- Separate feed-forward MLPs per observable:
    * w_p (and xi_0): 2 hidden layers x 200 ReLU neurons
    * DeltaSigma (and xi_2): 3 hidden layers x 200 ReLU neurons
- Adam optimizer (lr=0.001), MSE loss, 90%/10% train/validation split.
- Exports raw weights to pure-NumPy arrays for ultra-fast batched MCMC evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import numpy as np
from scipy.stats import qmc
from sklearn.neural_network import MLPRegressor

from .catalog import SubhaloCatalog
from .observables import compute_delta_sigma, compute_multipoles, compute_wp
from .shame import BOSS_2305_BOUNDS, SHAMeModel, SHAMeParams


def sample_latin_hypercube(
    bounds: np.ndarray,
    n_samples: int,
    seed: int = 42,
) -> np.ndarray:
    """Draw a space-filling Latin Hypercube design inside parameter `bounds` of shape (D, 2)."""
    bounds = np.asarray(bounds, dtype=np.float64)
    dim = bounds.shape[0]
    sampler = qmc.LatinHypercube(d=dim, seed=seed)
    unit = sampler.random(n=n_samples)
    return qmc.scale(unit, bounds[:, 0], bounds[:, 1])


@dataclass
class TrainingSet:
    """Simulated SHAMe parameter-to-observable training dataset."""

    theta: np.ndarray  # (N_samples, 5)
    bounds: np.ndarray  # (5, 2)
    rp_centers: np.ndarray  # (N_rp,)
    observables: dict[str, np.ndarray]  # stat_name -> (N_samples, N_bins)
    s_centers: np.ndarray | None = None

    def save_npz(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "theta": self.theta,
            "bounds": self.bounds,
            "rp_centers": self.rp_centers,
            "stat_names": np.asarray(list(self.observables.keys())),
        }
        if self.s_centers is not None:
            payload["s_centers"] = self.s_centers
        for k, v in self.observables.items():
            payload[f"obs_{k}"] = v
        np.savez_compressed(path, **payload)

    @classmethod
    def load_npz(cls, path: str | Path) -> "TrainingSet":
        data = np.load(path, allow_pickle=False)
        stat_names = [str(s) for s in data["stat_names"]]
        obs = {k: data[f"obs_{k}"] for k in stat_names}
        s_centers = data["s_centers"] if "s_centers" in data else None
        return cls(
            theta=data["theta"],
            bounds=data["bounds"],
            rp_centers=data["rp_centers"],
            observables=obs,
            s_centers=s_centers,
        )


def generate_training_set(
    shame_model: SHAMeModel,
    dm_positions: np.ndarray,
    number_density: float,
    rp_bins: np.ndarray,
    pi_max: float = 100.0,
    bounds: np.ndarray = BOSS_2305_BOUNDS,
    n_samples: int = 200,
    n_realizations: int = 2,
    include_multipoles: bool = False,
    s_bins: np.ndarray | None = None,
    use_rsd_wp: bool = False,
    average_los: bool = True,
    nthreads: int = 1,
    backend: str = "auto",
    seed: int = 42,
    progress_callback: Callable[[int, int], None] | None = None,
) -> TrainingSet:
    """Evaluate SHAMe + GC/GGL across an LHS design to construct emulator training data.

    Matches arXiv:2305.09637 Sec. 3.2: evaluates SHAMe `n_realizations` (default 2) times per
    parameter vector and averages observables to suppress stochastic scatter noise.
    """
    theta_all = sample_latin_hypercube(bounds=bounds, n_samples=n_samples, seed=seed)
    cat: SubhaloCatalog = shame_model.catalog
    n_rp = len(rp_bins) - 1
    wp_all = np.empty((n_samples, n_rp), dtype=np.float64)
    ds_all = np.empty((n_samples, n_rp), dtype=np.float64)

    if include_multipoles:
        if s_bins is None:
            s_bins = rp_bins
        n_s = len(s_bins) - 1
        xi0_all = np.empty((n_samples, n_s), dtype=np.float64)
        xi2_all = np.empty((n_samples, n_s), dtype=np.float64)
    else:
        xi0_all = None
        xi2_all = None

    rsd_fac = cat.cosmology.rsd_factor(cat.redshift)
    rp_centers = np.sqrt(rp_bins[:-1] * rp_bins[1:])
    s_centers = np.sqrt(s_bins[:-1] * s_bins[1:]) if (include_multipoles and s_bins is not None) else None

    for i in range(n_samples):
        params = SHAMeParams.from_array(theta_all[i])
        wp_acc = np.zeros(n_rp, dtype=np.float64)
        ds_acc = np.zeros(n_rp, dtype=np.float64)
        xi0_acc = np.zeros(len(s_bins) - 1, dtype=np.float64) if include_multipoles else None
        xi2_acc = np.zeros(len(s_bins) - 1, dtype=np.float64) if include_multipoles else None

        for r in range(n_realizations):
            rng_ir = np.random.default_rng(seed * 100003 + i * 97 + r)
            gal = shame_model.populate(params, number_density=number_density, rng=rng_ir)
            _, wp_r = compute_wp(
                gal.pos,
                box_size=cat.box_size,
                rp_bins=rp_bins,
                pi_max=pi_max,
                vel=gal.vel if use_rsd_wp else None,
                rsd_factor=rsd_fac if use_rsd_wp else None,
                average_los=average_los,
                nthreads=nthreads,
                backend=backend,
            )
            _, ds_r = compute_delta_sigma(
                gal.pos,
                dm_pos=dm_positions,
                box_size=cat.box_size,
                rp_bins=rp_bins,
                pi_max=pi_max,
                omega_m=cat.cosmology.omega_m,
                average_los=average_los,
                nthreads=nthreads,
                backend=backend,
            )
            wp_acc += wp_r
            ds_acc += ds_r

            if include_multipoles and s_bins is not None and xi0_acc is not None and xi2_acc is not None:
                _, mult = compute_multipoles(
                    gal.pos,
                    vel=gal.vel,
                    box_size=cat.box_size,
                    s_bins=s_bins,
                    rsd_factor=rsd_fac,
                    ells=(0, 2),
                    average_los=average_los,
                    nthreads=nthreads,
                    backend=backend,
                )
                xi0_acc += mult[0]
                xi2_acc += mult[2]

        wp_all[i] = wp_acc / float(n_realizations)
        ds_all[i] = ds_acc / float(n_realizations)
        if include_multipoles and xi0_all is not None and xi2_all is not None and xi0_acc is not None and xi2_acc is not None:
            xi0_all[i] = xi0_acc / float(n_realizations)
            xi2_all[i] = xi2_acc / float(n_realizations)

        if progress_callback is not None:
            progress_callback(i + 1, n_samples)

    observables: dict[str, np.ndarray] = {"wp": wp_all, "delta_sigma": ds_all}
    if include_multipoles and xi0_all is not None and xi2_all is not None:
        observables["xi0"] = xi0_all
        observables["xi2"] = xi2_all

    return TrainingSet(
        theta=theta_all,
        bounds=np.asarray(bounds, dtype=np.float64),
        rp_centers=rp_centers,
        observables=observables,
        s_centers=s_centers,
    )


class MLPEmulator:
    """Fast pure-NumPy feed-forward ReLU neural network emulator for one summary statistic.

    Trained with Adam (lr=1e-3) and MSE loss on standardized inputs/outputs (optionally
    in log-space for strictly positive observables). Forward inference runs purely in
    vectorized NumPy/BLAS so 100k batched evaluations take milliseconds on CPU.
    """

    def __init__(
        self,
        name: str,
        hidden_layer_sizes: tuple[int, ...] = (200, 200),
        log_target: bool = False,
        learning_rate: float = 1e-3,
        max_iter: int = 500,
        alpha_l2: float = 1e-4,
        val_fraction: float = 0.1,
        seed: int = 42,
    ) -> None:
        self.name = name
        self.hidden_layer_sizes = tuple(hidden_layer_sizes)
        self.log_target = bool(log_target)
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.alpha_l2 = float(alpha_l2)
        self.val_fraction = float(val_fraction)
        self.seed = int(seed)

        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None
        self.y_mean: np.ndarray | None = None
        self.y_std: np.ndarray | None = None
        self.y_shift: np.ndarray | None = None
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self.val_metrics: dict[str, float] = {}

    def _transform_y(self, y: np.ndarray, fit: bool) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        if self.log_target:
            if fit:
                min_y = np.min(y, axis=0)
                # Shift only if any training values are non-positive
                self.y_shift = np.where(min_y <= 0.0, -min_y + 1.0, 0.0)
            assert self.y_shift is not None
            y_work = np.log(np.maximum(y + self.y_shift[None, :], 1e-12))
        else:
            if fit:
                self.y_shift = np.zeros(y.shape[1], dtype=np.float64)
            y_work = y

        if fit:
            self.y_mean = np.mean(y_work, axis=0)
            self.y_std = np.std(y_work, axis=0)
            self.y_std = np.where(self.y_std > 1e-12, self.y_std, 1.0)
        assert self.y_mean is not None and self.y_std is not None
        return (y_work - self.y_mean[None, :]) / self.y_std[None, :]

    def _inverse_transform_y(self, y_norm: np.ndarray) -> np.ndarray:
        assert self.y_mean is not None and self.y_std is not None and self.y_shift is not None
        y_work = y_norm * self.y_std[None, :] + self.y_mean[None, :]
        if self.log_target:
            return np.exp(y_work) - self.y_shift[None, :]
        return y_work

    def fit(self, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        """Train the MLP on 90% of data and evaluate validation accuracy on the held-out 10%."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
            raise ValueError("x and y must be 2D arrays with matching number of rows.")

        rng = np.random.default_rng(self.seed)
        n_total = len(x)
        perm = rng.permutation(n_total)
        n_val = max(1, int(round(self.val_fraction * n_total)))
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]

        x_tr, y_tr = x[train_idx], y[train_idx]
        x_val, y_val = x[val_idx], y[val_idx]

        self.x_mean = np.mean(x_tr, axis=0)
        self.x_std = np.std(x_tr, axis=0)
        self.x_std = np.where(self.x_std > 1e-12, self.x_std, 1.0)

        x_tr_norm = (x_tr - self.x_mean[None, :]) / self.x_std[None, :]
        y_tr_norm = self._transform_y(y_tr, fit=True)

        mlp = MLPRegressor(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation="relu",
            solver="adam",
            alpha=self.alpha_l2,
            batch_size=min(256, max(16, len(x_tr) // 8)),
            learning_rate_init=self.learning_rate,
            max_iter=self.max_iter,
            early_stopping=len(x_tr) >= 100,
            validation_fraction=0.1,
            n_iter_no_change=25,
            random_state=self.seed,
        )
        mlp.fit(x_tr_norm, y_tr_norm)

        self.weights = [np.asarray(w, dtype=np.float64) for w in mlp.coefs_]
        self.biases = [np.asarray(b, dtype=np.float64) for b in mlp.intercepts_]

        pred_val = self.predict(x_val)
        err = pred_val - y_val
        denom = np.maximum(np.abs(y_val), 1e-6)
        rel_err = np.abs(err) / denom
        self.val_metrics = {
            "val_rmse": float(np.sqrt(np.mean(err**2))),
            "val_median_rel_err": float(np.median(rel_err)),
            "val_mean_rel_err": float(np.mean(rel_err)),
        }
        return dict(self.val_metrics)

    def predict(self, theta: np.ndarray) -> np.ndarray:
        """Pure-NumPy vectorized forward pass for single vector (D,) or batch (N, D)."""
        if not self.weights or self.x_mean is None or self.x_std is None:
            raise RuntimeError("MLPEmulator must be fitted or loaded before calling predict.")
        arr = np.asarray(theta, dtype=np.float64)
        single = arr.ndim == 1
        x = arr[None, :] if single else arr

        h = (x - self.x_mean[None, :]) / self.x_std[None, :]
        for layer_idx in range(len(self.weights) - 1):
            h = np.maximum(0.0, h @ self.weights[layer_idx] + self.biases[layer_idx])
        y_norm = h @ self.weights[-1] + self.biases[-1]
        y_out = self._inverse_transform_y(y_norm)
        return y_out[0] if single else y_out

    def to_dict(self, prefix: str = "") -> dict[str, np.ndarray]:
        d: dict[str, np.ndarray] = {
            f"{prefix}x_mean": self.x_mean,
            f"{prefix}x_std": self.x_std,
            f"{prefix}y_mean": self.y_mean,
            f"{prefix}y_std": self.y_std,
            f"{prefix}y_shift": self.y_shift,
            f"{prefix}log_target": np.array(self.log_target, dtype=bool),
            f"{prefix}n_layers": np.array(len(self.weights), dtype=np.int64),
        }
        for idx, (w, b) in enumerate(zip(self.weights, self.biases)):
            d[f"{prefix}W_{idx}"] = w
            d[f"{prefix}b_{idx}"] = b
        return d

    @classmethod
    def from_dict(cls, name: str, data: dict[str, np.ndarray], prefix: str = "") -> "MLPEmulator":
        n_layers = int(data[f"{prefix}n_layers"])
        weights = [np.asarray(data[f"{prefix}W_{i}"], dtype=np.float64) for i in range(n_layers)]
        biases = [np.asarray(data[f"{prefix}b_{i}"], dtype=np.float64) for i in range(n_layers)]
        hidden = tuple(w.shape[1] for w in weights[:-1])
        emu = cls(name=name, hidden_layer_sizes=hidden, log_target=bool(data[f"{prefix}log_target"]))
        emu.x_mean = np.asarray(data[f"{prefix}x_mean"], dtype=np.float64)
        emu.x_std = np.asarray(data[f"{prefix}x_std"], dtype=np.float64)
        emu.y_mean = np.asarray(data[f"{prefix}y_mean"], dtype=np.float64)
        emu.y_std = np.asarray(data[f"{prefix}y_std"], dtype=np.float64)
        emu.y_shift = np.asarray(data[f"{prefix}y_shift"], dtype=np.float64)
        emu.weights = weights
        emu.biases = biases
        return emu


class SHAMeEmulatorSuite:
    """Bundle of per-statistic MLP emulators matching arXiv:2211.11745 & arXiv:2305.09637.

    Default hidden layer sizes follow Sec. 3.2 of arXiv:2305.09637:
    - wp, xi0: (200, 200)
    - delta_sigma, xi2: (200, 200, 200)
    """

    DEFAULT_ARCHITECTURES: dict[str, tuple[int, ...]] = {
        "wp": (200, 200),
        "xi0": (200, 200),
        "delta_sigma": (200, 200, 200),
        "xi2": (200, 200, 200),
    }

    def __init__(
        self,
        bounds: np.ndarray,
        rp_centers: np.ndarray,
        emulators: dict[str, MLPEmulator],
        s_centers: np.ndarray | None = None,
    ) -> None:
        self.bounds = np.asarray(bounds, dtype=np.float64)
        self.rp_centers = np.asarray(rp_centers, dtype=np.float64)
        self.emulators = dict(emulators)
        self.s_centers = None if s_centers is None else np.asarray(s_centers, dtype=np.float64)

    @classmethod
    def train_from_dataset(
        cls,
        dataset: TrainingSet,
        architectures: dict[str, tuple[int, ...]] | None = None,
        max_iter: int = 500,
        learning_rate: float = 1e-3,
        seed: int = 42,
    ) -> tuple["SHAMeEmulatorSuite", dict[str, dict[str, float]]]:
        arch = dict(cls.DEFAULT_ARCHITECTURES)
        if architectures is not None:
            arch.update(architectures)

        emulators: dict[str, MLPEmulator] = {}
        metrics: dict[str, dict[str, float]] = {}
        for stat_idx, (stat_name, y_data) in enumerate(dataset.observables.items()):
            layers = arch.get(stat_name, (200, 200))
            # Use log-space for strictly positive statistics (w_p, DeltaSigma when positive)
            use_log = stat_name in ("wp", "delta_sigma") and bool(np.all(y_data > 0.0))
            emu = MLPEmulator(
                name=stat_name,
                hidden_layer_sizes=layers,
                log_target=use_log,
                learning_rate=learning_rate,
                max_iter=max_iter,
                seed=seed + stat_idx,
            )
            metrics[stat_name] = emu.fit(dataset.theta, y_data)
            emulators[stat_name] = emu

        suite = cls(
            bounds=dataset.bounds,
            rp_centers=dataset.rp_centers,
            emulators=emulators,
            s_centers=dataset.s_centers,
        )
        return suite, metrics

    def predict(self, theta: np.ndarray, stats: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
        keys = tuple(self.emulators.keys()) if stats is None else stats
        return {k: self.emulators[k].predict(theta) for k in keys}

    def save_npz(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "bounds": self.bounds,
            "rp_centers": self.rp_centers,
            "stat_names": np.asarray(list(self.emulators.keys())),
        }
        if self.s_centers is not None:
            payload["s_centers"] = self.s_centers
        for name, emu in self.emulators.items():
            payload.update(emu.to_dict(prefix=f"{name}__"))
        np.savez_compressed(path, **payload)

    @classmethod
    def load_npz(cls, path: str | Path) -> "SHAMeEmulatorSuite":
        raw = np.load(path, allow_pickle=False)
        data = {k: raw[k] for k in raw.files}
        stat_names = [str(s) for s in data["stat_names"]]
        emulators = {
            name: MLPEmulator.from_dict(name, data, prefix=f"{name}__") for name in stat_names
        }
        return cls(
            bounds=data["bounds"],
            rp_centers=data["rp_centers"],
            emulators=emulators,
            s_centers=data["s_centers"] if "s_centers" in data else None,
        )
