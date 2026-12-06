"""Subhalo Abundance Matching extended (SHAMe) galaxy population engine.

Implements the exact 5-parameter SHAMe model from:
- Contreras, Angulo & Zennaro (2021a), arXiv:2005.03672 (tunable GAB swapping)
- Contreras, Angulo & Zennaro (2021c), arXiv:2012.06596 (orphans & stripping)
- Contreras et al. (2023a), arXiv:2211.11745 (luminosity attenuation & GGL)
- Contreras, Chaves-Montero & Angulo (2023), arXiv:2305.09637 (BOSS GC+GGL)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .catalog import SubhaloCatalog
from .cosmology import Cosmology, G_ASTRO, MPC_PER_KMS_IN_GYR
from .luminosity import BLANTON_2001_R_BAND, SchechterLuminosityFunction, TabulatedPropertyFunction


@dataclass(frozen=True)
class SHAMeParams:
    """Five free parameters of the SHAMe model (arXiv:2211.11745 & arXiv:2305.09637).

    Parameters
    ----------
    sigma_lum : float
        Gaussian scatter between V_peak and galaxy absolute magnitude M_r [mag]
        (or log10(M_*) [dex] when using stellar mass matching).
    log10_t_merger : float
        log10 of dimensionless dynamical friction timescale factor t_merger.
    f_k_cen_plus_sat : float
        Mean assembly bias parameter (f_{k,cen} + f_{k,sat}) / 2 in [-0.5, 0.5].
    f_k_cen_minus_sat : float
        Half-difference assembly bias parameter (f_{k,cen} - f_{k,sat}) / 2 in [-0.5, 0.5].
    beta_lum_tdyn : float
        Satellite luminosity attenuation / removal time threshold beta_lum * t_dyn [Gyr]
        (as directly parameterized in arXiv:2305.09637 Eq. 9: [0, 9] Gyr).
    f_s : float, optional
        Optional subhalo mass-stripping threshold M_sub < f_s * M_peak from arXiv:2012.06596.
        When None (default for arXiv:2211.11745 & 2305.09637), only t_infall > beta_lum * t_dyn is used.
    """

    sigma_lum: float
    log10_t_merger: float
    f_k_cen_plus_sat: float
    f_k_cen_minus_sat: float
    beta_lum_tdyn: float
    f_s: float | None = None

    @property
    def t_merger(self) -> float:
        return float(10.0**self.log10_t_merger)

    @property
    def f_k_cen(self) -> float:
        return float(np.clip(self.f_k_cen_plus_sat + self.f_k_cen_minus_sat, -1.0, 1.0))

    @property
    def f_k_sat(self) -> float:
        return float(np.clip(self.f_k_cen_plus_sat - self.f_k_cen_minus_sat, -1.0, 1.0))

    def to_array(self) -> np.ndarray:
        """Convert the 5 SHAMe parameters to a 1D float64 vector."""
        return np.array(
            [
                self.sigma_lum,
                self.log10_t_merger,
                self.f_k_cen_plus_sat,
                self.f_k_cen_minus_sat,
                self.beta_lum_tdyn,
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_array(cls, theta: np.ndarray, f_s: float | None = None) -> "SHAMeParams":
        arr = np.asarray(theta, dtype=np.float64)
        if arr.shape != (5,):
            raise ValueError(f"Expected 5 SHAMe parameters, got shape {arr.shape}.")
        return cls(
            sigma_lum=float(arr[0]),
            log10_t_merger=float(arr[1]),
            f_k_cen_plus_sat=float(arr[2]),
            f_k_cen_minus_sat=float(arr[3]),
            beta_lum_tdyn=float(arr[4]),
            f_s=f_s,
        )

    @classmethod
    def from_beta_dimensionless(
        cls,
        sigma_lum: float,
        log10_t_merger: float,
        f_k_cen_plus_sat: float,
        f_k_cen_minus_sat: float,
        beta_lum: float,
        cosmology: Cosmology,
        redshift: float,
        f_s: float | None = None,
    ) -> "SHAMeParams":
        """Construct SHAMeParams from dimensionless beta_lum (arXiv:2211.11745 convention)."""
        return cls(
            sigma_lum=sigma_lum,
            log10_t_merger=log10_t_merger,
            f_k_cen_plus_sat=f_k_cen_plus_sat,
            f_k_cen_minus_sat=f_k_cen_minus_sat,
            beta_lum_tdyn=float(beta_lum * cosmology.t_dyn_gyr(redshift)),
            f_s=f_s,
        )


SHAME_PARAM_NAMES: tuple[str, ...] = (
    "sigma_lum",
    "log10_t_merger",
    "f_k_cen_plus_sat",
    "f_k_cen_minus_sat",
    "beta_lum_tdyn",
)

# Exact flat prior bounds from arXiv:2305.09637 Eq. (9)
BOSS_2305_BOUNDS: np.ndarray = np.array(
    [
        [0.0, 2.0],  # sigma_lum [mag]
        [-1.5, 1.2],  # log10(t_merger)
        [-0.5, 0.5],  # f_{k,cen+sat}
        [-0.5, 0.5],  # f_{k,cen-sat}
        [0.0, 9.0],  # beta_lum * t_dyn [Gyr]
    ],
    dtype=np.float64,
)


def tng300_2211_bounds(cosmology: Cosmology, redshift: float = 0.0) -> np.ndarray:
    """Exact flat prior bounds from arXiv:2211.11745 Eq. (7) converted to beta_lum * t_dyn."""
    t_dyn = cosmology.t_dyn_gyr(redshift)
    return np.array(
        [
            [0.0, 0.3],  # sigma_lum
            [-1.5, 1.2],  # log10(t_merger)
            [-0.5, 0.5],  # f_{k,cen+sat}
            [-0.5, 0.5],  # f_{k,cen-sat}
            [2.5 * t_dyn, 10.5 * t_dyn],  # beta_lum in [2.5, 10.5]
        ],
        dtype=np.float64,
    )


def compute_dynamical_friction_time(
    t_merger: float,
    d_host: np.ndarray,
    v_host: np.ndarray,
    m_host: np.ndarray,
    m_sub: np.ndarray,
    h: float,
) -> np.ndarray:
    """Modified Binney & Tremaine (1987) Eq. (7.26) dynamical friction merger time [Gyr].

    Matches Eq. (1) of arXiv:2211.11745 & arXiv:2305.09637:

        t_df = 1.17 * t_merger * d_host^2 * V_host * (M_host / 1e13)^{1/2}
               / [ G * ln(M_host / M_sub + 1) * M_sub ]

    Parameters
    ----------
    t_merger : float
        Dimensionless merger timescale free parameter.
    d_host : ndarray
        Subhalo distance to host halo center at orphan creation [h^-1 Mpc].
    v_host : ndarray
        Host halo virial velocity [km/s].
    m_host : ndarray
        Host halo virial mass [h^-1 Msun].
    m_sub : ndarray
        Subhalo mass at orphan creation [h^-1 Msun].
    h : float
        Dimensionless Hubble parameter H_0 / (100 km s^-1 Mpc^-1).

    Returns
    -------
    t_df : ndarray
        Dynamical friction merger time in Gyr.
    """
    d_h = np.asarray(d_host, dtype=np.float64)
    v_h = np.asarray(v_host, dtype=np.float64)
    m_h = np.maximum(np.asarray(m_host, dtype=np.float64), 1.0)
    m_s = np.maximum(np.asarray(m_sub, dtype=np.float64), 1.0)

    # Unit analysis:
    # d_h^2 [h^-2 Mpc^2] * v_h [km/s] / (G [Mpc (km/s)^2 Msun^-1] * m_s [h^-1 Msun])
    # = (h^-1 Mpc) / (km/s)  -> multiply by (MPC_PER_KMS_IN_GYR / h) to convert to Gyr.
    coulomb = np.log(m_h / m_s + 1.0)
    num = 1.17 * t_merger * (d_h**2) * v_h * np.sqrt(m_h / 1e13)
    den = G_ASTRO * np.maximum(coulomb, 1e-12) * m_s
    return (num / den) * (MPC_PER_KMS_IN_GYR / h)


def apply_assembly_bias_swapping(
    vpeak: np.ndarray,
    values: np.ndarray,
    b1: np.ndarray,
    is_central: np.ndarray,
    f_k_cen: float,
    f_k_sat: float,
    higher_is_brighter: bool = False,
    dlog_vpeak: float = 0.05,
    min_bin_count: int = 20,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply Contreras, Angulo & Zennaro (2021a) Sec. 4 tunable assembly bias swapping.

    Independently for centrals (using f_k_cen) and satellites (using f_k_sat), partitions
    objects into narrow bins of log10(V_peak) and reassigns the bin's exact multiset of
    luminosity/mass values according to each object's individual bias b_1:
      1. Sort objects in bin by b_1 ascending if f_k > 0, else descending.
      2. Normalized rank g_k = rank / N in [0, (N-1)/N].
      3. Let f_k' = 1 - |f_k| and draw g_k' ~ Uniform(max(g_k - f_k', 0), min(g_k + f_k', 1)).
         For f_k = 0, randomly permute values within the bin (no extra correlation with b_1).
      4. Assign sorted luminosity/mass values (faintest to brightest) in increasing order of g_k',
         so the largest g_k' receives the brightest/most massive galaxy.

    Strictly preserves:
    - The exact luminosity/stellar mass distribution inside every V_peak bin.
    - The global luminosity function and scatter.
    - The exact central and satellite fraction at any brightness threshold.
    """
    if rng is None:
        rng = np.random.default_rng()

    out = np.asarray(values, dtype=np.float64).copy()
    log_vp = np.log10(np.maximum(np.asarray(vpeak, dtype=np.float64), 1e-6))
    b1_arr = np.asarray(b1, dtype=np.float64)
    cen_mask = np.asarray(is_central, dtype=bool)

    for pop_mask, f_k in ((cen_mask, float(f_k_cen)), (~cen_mask, float(f_k_sat))):
        pop_idx = np.where(pop_mask)[0]
        n_pop = len(pop_idx)
        if n_pop < 2:
            continue

        # Build narrow log10(V_peak) bins, merging sparse tail bins so each has >= min_bin_count
        pop_log_vp = log_vp[pop_idx]
        vp_min, vp_max = float(np.min(pop_log_vp)), float(np.max(pop_log_vp))
        if vp_max <= vp_min:
            bins_list = [pop_idx]
        else:
            n_bins = max(1, int(np.ceil((vp_max - vp_min) / dlog_vpeak)))
            edges = np.linspace(vp_min, vp_max + 1e-9, n_bins + 1)
            bin_ids = np.clip(np.digitize(pop_log_vp, edges) - 1, 0, n_bins - 1)
            # Group indices by bin and merge tiny bins into neighbors
            order_bins = np.argsort(bin_ids, kind="mergesort")
            sorted_idx = pop_idx[order_bins]
            sorted_bid = bin_ids[order_bins]
            splits = np.flatnonzero(np.diff(sorted_bid)) + 1
            raw_groups = np.split(sorted_idx, splits)

            bins_list = []
            buf: list[np.ndarray] = []
            buf_len = 0
            for grp in raw_groups:
                buf.append(grp)
                buf_len += len(grp)
                if buf_len >= min_bin_count:
                    bins_list.append(np.concatenate(buf) if len(buf) > 1 else buf[0])
                    buf = []
                    buf_len = 0
            if buf:
                tail = np.concatenate(buf) if len(buf) > 1 else buf[0]
                if bins_list and len(tail) < min_bin_count // 2:
                    bins_list[-1] = np.concatenate([bins_list[-1], tail])
                else:
                    bins_list.append(tail)

        f_k_clipped = float(np.clip(f_k, -1.0, 1.0))
        abs_fk = abs(f_k_clipped)
        f_k_prime = 1.0 - abs_fk

        for grp in bins_list:
            n_bin = len(grp)
            if n_bin < 2:
                continue
            grp_vals = out[grp]
            if abs_fk == 0.0:
                out[grp] = rng.permutation(grp_vals)
                continue

            grp_b1 = b1_arr[grp]
            # Step 1: Sort by large-scale bias ascending (f_k > 0) or descending (f_k < 0)
            if f_k_clipped > 0.0:
                b_order = np.argsort(grp_b1, kind="mergesort")
            else:
                b_order = np.argsort(-grp_b1, kind="mergesort")

            # Step 2: Normalized rank g_k = rank / N in [0, (N-1)/N]
            g_k = np.arange(n_bin, dtype=np.float64) / float(n_bin)

            # Step 3: Draw g_k' ~ Uniform(max(g_k - f_k', 0), min(g_k + f_k', 1))
            if f_k_prime == 0.0:
                g_k_prime = g_k
            else:
                lo = np.maximum(g_k - f_k_prime, 0.0)
                hi = np.minimum(g_k + f_k_prime, 1.0)
                g_k_prime = rng.uniform(lo, hi)

            # Step 4: Reassign bin values so largest g_k' gets the brightest/most massive value
            # Faintest-to-brightest order:
            #   for magnitudes (higher_is_brighter=False): descending M_r (faint -> bright)
            #   for log M_*    (higher_is_brighter=True):  ascending log M_* (low -> high)
            vals_faint_to_bright = np.sort(grp_vals) if higher_is_brighter else np.sort(grp_vals)[::-1]
            gp_order = np.argsort(g_k_prime, kind="mergesort")
            assigned_in_b_order = np.empty(n_bin, dtype=np.float64)
            assigned_in_b_order[gp_order] = vals_faint_to_bright
            out[grp[b_order]] = assigned_in_b_order

    return out


@dataclass
class GalaxyCatalog:
    """Mock galaxy catalog generated by SHAMe."""

    pos: np.ndarray  # (N_gal, 3) h^-1 Mpc
    vel: np.ndarray  # (N_gal, 3) km/s
    luminosity: np.ndarray  # (N_gal,) M_r [mag] or log10(M_*)
    is_central: np.ndarray  # (N_gal,) bool
    is_orphan: np.ndarray  # (N_gal,) bool
    halo_id: np.ndarray  # (N_gal,) int64
    host_mass: np.ndarray  # (N_gal,) h^-1 Msun
    vpeak: np.ndarray  # (N_gal,) km/s
    vmax: np.ndarray  # (N_gal,) km/s
    b1: np.ndarray  # (N_gal,)
    parent_indices: np.ndarray  # (N_gal,) indices into SubhaloCatalog
    box_size: float
    redshift: float
    cosmology: Cosmology
    params: SHAMeParams
    higher_is_brighter: bool = False

    @property
    def size(self) -> int:
        return int(len(self.luminosity))

    @property
    def box_volume(self) -> float:
        return float(self.box_size**3)

    @property
    def number_density(self) -> float:
        return float(self.size) / self.box_volume

    @property
    def satellite_fraction(self) -> float:
        if self.size == 0:
            return 0.0
        return float(np.mean(~self.is_central))

    @property
    def orphan_fraction(self) -> float:
        if self.size == 0:
            return 0.0
        return float(np.mean(self.is_orphan))


class SHAMeModel:
    """Five-parameter Subhalo Abundance Matching extended (SHAMe) model.

    Populates a gravity-only SubhaloCatalog with mock galaxies matching a target
    number density.
    """

    def __init__(
        self,
        catalog: SubhaloCatalog,
        luminosity_function: SchechterLuminosityFunction | TabulatedPropertyFunction = BLANTON_2001_R_BAND,
        dlog_vpeak_bin: float = 0.05,
        min_vpeak_bin_count: int = 20,
        attenuate_orphans: bool = True,
    ) -> None:
        if catalog.b1 is None:
            raise ValueError(
                "SubhaloCatalog.b1 must be computed before running SHAMeModel. "
                "Call catalog.with_individual_bias(dm_positions) first."
            )
        self.catalog = catalog
        self.luminosity_function = luminosity_function
        self.dlog_vpeak_bin = float(dlog_vpeak_bin)
        self.min_vpeak_bin_count = int(min_vpeak_bin_count)
        self.attenuate_orphans = bool(attenuate_orphans)
        self.higher_is_brighter = (
            luminosity_function.higher_is_brighter
            if isinstance(luminosity_function, TabulatedPropertyFunction)
            else False
        )

        # Precompute unit-t_merger dynamical friction timescale for all orphans
        orp_mask = catalog.is_orphan
        self._t_df_unit = np.full(catalog.size, np.inf, dtype=np.float64)
        if np.any(orp_mask):
            self._t_df_unit[orp_mask] = compute_dynamical_friction_time(
                t_merger=1.0,
                d_host=catalog.d_host[orp_mask],
                v_host=catalog.host_vel[orp_mask],
                m_host=catalog.host_mass[orp_mask],
                m_sub=catalog.m_sub[orp_mask],
                h=catalog.cosmology.h,
            )

    def surviving_mask(self, params: SHAMeParams) -> np.ndarray:
        """Compute boolean mask of subhalos surviving orphan merging and satellite attenuation."""
        cat = self.catalog
        keep = np.ones(cat.size, dtype=bool)

        # 1. Orphan dynamical friction survival: keep orphans with t_infall <= t_merger * t_df_unit
        orp_mask = cat.is_orphan
        if np.any(orp_mask):
            t_df = params.t_merger * self._t_df_unit[orp_mask]
            keep[orp_mask] &= cat.t_infall[orp_mask] <= t_df

        # 2. Satellite luminosity attenuation: exclude satellites with t_infall > beta_lum * t_dyn
        if self.attenuate_orphans:
            sat_mask = ~cat.is_central
        else:
            sat_mask = (~cat.is_central) & (~cat.is_orphan)
        if np.any(sat_mask):
            keep[sat_mask] &= cat.t_infall[sat_mask] <= params.beta_lum_tdyn

        # 3. Optional tidal mass-stripping disruption (arXiv:2012.06596): M_sub < f_s * M_peak
        if params.f_s is not None and params.f_s > 0.0:
            res_sat = (~cat.is_central) & (~cat.is_orphan)
            keep[res_sat] &= cat.m_sub[res_sat] >= params.f_s * cat.m_peak[res_sat]

        return keep

    def assign_all_luminosities(
        self,
        params: SHAMeParams,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Assign scattered & assembly-bias-adjusted luminosities to all surviving subhalos.

        Returns
        -------
        surviving_indices : ndarray of int64
            Indices into `self.catalog` of surviving subhalos.
        luminosities : ndarray of float64
            Assigned M_r (or log10 M_*) for each surviving subhalo.
        """
        if rng is None:
            rng = np.random.default_rng()

        cat = self.catalog
        surv_idx = np.where(self.surviving_mask(params))[0]
        n_surv = len(surv_idx)
        if n_surv == 0:
            raise RuntimeError("No subhalos survived orphan/attenuation cuts.")

        # Abundance match V_peak (descending) to cumulative luminosity function
        vp_surv = cat.vpeak[surv_idx]
        order_vp = np.argsort(-vp_surv, kind="mergesort")
        n_cum = (np.arange(n_surv, dtype=np.float64) + 0.5) / cat.box_volume

        if isinstance(self.luminosity_function, SchechterLuminosityFunction):
            lum_sorted = self.luminosity_function.magnitude_from_number_density(n_cum)
        else:
            lum_sorted = self.luminosity_function.value_from_number_density(n_cum)

        lum_am = np.empty(n_surv, dtype=np.float64)
        lum_am[order_vp] = lum_sorted

        # Add Gaussian scatter sigma_lum
        if params.sigma_lum > 0.0:
            lum_scat = lum_am + rng.normal(0.0, params.sigma_lum, size=n_surv)
        else:
            lum_scat = lum_am

        # Apply tunable galaxy assembly bias swapping (Contreras et al. 2021a)
        # Note: Even for f_k == 0, skipping vs random permutation within identical V_peak bins
        # is statistically equivalent; we invoke swapping whenever f_k_cen != 0 or f_k_sat != 0.
        if params.f_k_cen != 0.0 or params.f_k_sat != 0.0:
            lum_final = apply_assembly_bias_swapping(
                vpeak=vp_surv,
                values=lum_scat,
                b1=cat.b1[surv_idx],
                is_central=cat.is_central[surv_idx],
                f_k_cen=params.f_k_cen,
                f_k_sat=params.f_k_sat,
                higher_is_brighter=self.higher_is_brighter,
                dlog_vpeak=self.dlog_vpeak_bin,
                min_bin_count=self.min_vpeak_bin_count,
                rng=rng,
            )
        else:
            lum_final = lum_scat

        return surv_idx, lum_final

    def populate(
        self,
        params: SHAMeParams,
        number_density: float,
        rng: np.random.Generator | None = None,
    ) -> GalaxyCatalog:
        """Populate the simulation box with a fixed-number-density SHAMe galaxy sample."""
        cat = self.catalog
        n_target = int(np.round(number_density * cat.box_volume))
        if n_target <= 0:
            raise ValueError(f"Target galaxy count must be positive, got {n_target}.")

        surv_idx, lum = self.assign_all_luminosities(params, rng=rng)
        if len(surv_idx) < n_target:
            raise ValueError(
                f"Only {len(surv_idx)} surviving subhalos available for target N={n_target} "
                f"(number_density={number_density})."
            )

        # Select top n_target brightest (most negative M_r, or largest log M_*)
        if self.higher_is_brighter:
            top_local = np.argpartition(-lum, n_target - 1)[:n_target]
            top_local = top_local[np.argsort(-lum[top_local])]
        else:
            top_local = np.argpartition(lum, n_target - 1)[:n_target]
            top_local = top_local[np.argsort(lum[top_local])]

        sel_idx = surv_idx[top_local]
        return GalaxyCatalog(
            pos=cat.pos[sel_idx].copy(),
            vel=cat.vel[sel_idx].copy(),
            luminosity=lum[top_local].copy(),
            is_central=cat.is_central[sel_idx].copy(),
            is_orphan=cat.is_orphan[sel_idx].copy(),
            halo_id=cat.halo_id[sel_idx].copy(),
            host_mass=cat.host_mass[sel_idx].copy(),
            vpeak=cat.vpeak[sel_idx].copy(),
            vmax=cat.vmax[sel_idx].copy(),
            b1=cat.b1[sel_idx].copy(),
            parent_indices=sel_idx.copy(),
            box_size=cat.box_size,
            redshift=cat.redshift,
            cosmology=cat.cosmology,
            params=params,
            higher_is_brighter=self.higher_is_brighter,
        )
