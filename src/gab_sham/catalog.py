"""Subhalo catalog data structures, HDF5/NPZ I/O, and synthetic N-body mock generator."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import h5py
import numpy as np

from .bias import compute_individual_bias
from .cosmology import Cosmology, PLANCK_2305, RHO_CRIT_0


@dataclass
class SubhaloCatalog:
    """Periodic gravity-only subhalo catalog (centrals + resolved satellites + orphans).

    All spatial coordinates are in comoving h^-1 Mpc in [0, box_size), velocities in km/s,
    masses in h^-1 Msun, circular velocities in km/s, and infall times in Gyr.
    """

    pos: np.ndarray  # (N, 3) h^-1 Mpc
    vel: np.ndarray  # (N, 3) km/s
    vpeak: np.ndarray  # (N,) km/s
    vmax: np.ndarray  # (N,) km/s
    is_central: np.ndarray  # (N,) bool
    is_orphan: np.ndarray  # (N,) bool
    halo_id: np.ndarray  # (N,) int64
    host_mass: np.ndarray  # (N,) h^-1 Msun
    host_vel: np.ndarray  # (N,) km/s (virial velocity at orphan creation / current)
    d_host: np.ndarray  # (N,) h^-1 Mpc (distance to host center at orphan creation)
    m_sub: np.ndarray  # (N,) h^-1 Msun (subhalo mass at orphan creation or current)
    m_peak: np.ndarray  # (N,) h^-1 Msun (peak subhalo mass)
    t_infall: np.ndarray  # (N,) Gyr (time since accretion; 0 for centrals)
    box_size: float  # h^-1 Mpc
    redshift: float
    cosmology: Cosmology
    b1: np.ndarray | None = None  # (N,) Paranjape+2018 individual bias-per-object

    def __post_init__(self) -> None:
        self.pos = np.mod(np.asarray(self.pos, dtype=np.float64), self.box_size)
        self.vel = np.asarray(self.vel, dtype=np.float64)
        self.vpeak = np.asarray(self.vpeak, dtype=np.float64)
        self.vmax = np.asarray(self.vmax, dtype=np.float64)
        self.is_central = np.asarray(self.is_central, dtype=bool)
        self.is_orphan = np.asarray(self.is_orphan, dtype=bool)
        self.halo_id = np.asarray(self.halo_id, dtype=np.int64)
        self.host_mass = np.asarray(self.host_mass, dtype=np.float64)
        self.host_vel = np.asarray(self.host_vel, dtype=np.float64)
        self.d_host = np.asarray(self.d_host, dtype=np.float64)
        self.m_sub = np.asarray(self.m_sub, dtype=np.float64)
        self.m_peak = np.asarray(self.m_peak, dtype=np.float64)
        self.t_infall = np.asarray(self.t_infall, dtype=np.float64)
        if self.b1 is not None:
            self.b1 = np.asarray(self.b1, dtype=np.float64)
        n = len(self.vpeak)
        if self.pos.shape != (n, 3) or self.vel.shape != (n, 3):
            raise ValueError("pos and vel must have shape (N, 3) matching vpeak length.")
        if np.any(self.is_central & self.is_orphan):
            raise ValueError("Central subhalos cannot be flagged as orphans.")

    @property
    def size(self) -> int:
        return int(len(self.vpeak))

    @property
    def box_volume(self) -> float:
        return float(self.box_size**3)

    def with_individual_bias(
        self,
        dm_positions: np.ndarray,
        ngrid: int = 128,
        k_min: float = 0.008,
        k_max: float = 0.316,
        assignment: str = "ngp",
        use_host_position: bool = False,
    ) -> "SubhaloCatalog":
        """Return a copy of the catalog with Paranjape+2018 individual bias b_1 populated."""
        if use_host_position:
            # Assign each halo's central b_1 to all its member subhalos
            cen_idx = np.where(self.is_central)[0]
            cen_b1 = compute_individual_bias(
                self.pos[cen_idx],
                dm_positions=dm_positions,
                box_size=self.box_size,
                ngrid=ngrid,
                k_min=k_min,
                k_max=k_max,
                assignment=assignment,
            )
            b1_map = dict(zip(self.halo_id[cen_idx].tolist(), cen_b1.tolist()))
            b1 = np.array([b1_map.get(int(hid), 0.0) for hid in self.halo_id], dtype=np.float64)
        else:
            b1 = compute_individual_bias(
                self.pos,
                dm_positions=dm_positions,
                box_size=self.box_size,
                ngrid=ngrid,
                k_min=k_min,
                k_max=k_max,
                assignment=assignment,
            )
        return replace(self, b1=b1)

    def save_hdf5(self, path: str | Path) -> None:
        """Save catalog to an HDF5 file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as f:
            for field in (
                "pos",
                "vel",
                "vpeak",
                "vmax",
                "is_central",
                "is_orphan",
                "halo_id",
                "host_mass",
                "host_vel",
                "d_host",
                "m_sub",
                "m_peak",
                "t_infall",
            ):
                f.create_dataset(field, data=getattr(self, field))
            if self.b1 is not None:
                f.create_dataset("b1", data=self.b1)
            f.attrs["box_size"] = self.box_size
            f.attrs["redshift"] = self.redshift
            f.attrs["cosmo_name"] = self.cosmology.name
            f.attrs["sigma8"] = self.cosmology.sigma8
            f.attrs["omega_m"] = self.cosmology.omega_m
            f.attrs["omega_b"] = self.cosmology.omega_b
            f.attrs["h"] = self.cosmology.h
            f.attrs["n_s"] = self.cosmology.n_s

    @classmethod
    def load_hdf5(cls, path: str | Path) -> "SubhaloCatalog":
        """Load catalog from an HDF5 file."""
        with h5py.File(path, "r") as f:
            cosmo = Cosmology(
                name=str(f.attrs["cosmo_name"]),
                sigma8=float(f.attrs["sigma8"]),
                omega_m=float(f.attrs["omega_m"]),
                omega_b=float(f.attrs["omega_b"]),
                h=float(f.attrs["h"]),
                n_s=float(f.attrs["n_s"]),
            )
            return cls(
                pos=f["pos"][:],
                vel=f["vel"][:],
                vpeak=f["vpeak"][:],
                vmax=f["vmax"][:],
                is_central=f["is_central"][:],
                is_orphan=f["is_orphan"][:],
                halo_id=f["halo_id"][:],
                host_mass=f["host_mass"][:],
                host_vel=f["host_vel"][:],
                d_host=f["d_host"][:],
                m_sub=f["m_sub"][:],
                m_peak=f["m_peak"][:],
                t_infall=f["t_infall"][:],
                box_size=float(f.attrs["box_size"]),
                redshift=float(f.attrs["redshift"]),
                cosmology=cosmo,
                b1=f["b1"][:] if "b1" in f else None,
            )


def generate_synthetic_catalog(
    box_size: float = 150.0,
    n_halos: int = 8000,
    n_dm: int = 80000,
    redshift: float = 0.364,
    cosmology: Cosmology = PLANCK_2305,
    ngrid_field: int = 32,
    seed: int = 42,
    compute_b1: bool = True,
) -> tuple[SubhaloCatalog, np.ndarray]:
    """Generate a physically structured synthetic periodic subhalo + DM catalog.

    Creates:
    - A 3D periodic log-normal large-scale density field with power spectrum P(k) ~ k / (1 + (k/k_eq)^2)^2
      scaled by cosmology.sigma8^2.
    - Host halos placed with mass-dependent bias following the density field, with realistic
      mass distribution (10^11.5 - 10^15 h^-1 Msun), virial radii, virial velocities, and V_peak.
    - Resolved satellites and orphan satellites distributed around host halos with NFW-like radial
      profiles, virial velocity dispersions, realistic infall times, and orbital parameters.
    - Dark matter particles composed of halo-bound NFW profiles plus diffuse large-scale field particles.

    Designed for fast, realistic unit, integration, and end-to-end MCMC recovery tests.
    """
    rng = np.random.default_rng(seed)
    n_g = ngrid_field

    # 1. Generate 3D Gaussian -> log-normal large-scale density field
    freq = np.fft.fftfreq(n_g, d=box_size / n_g) * (2.0 * np.pi)
    kx, ky, kz = np.meshgrid(freq, freq, freq, indexing="ij")
    kmag = np.sqrt(kx**2 + ky**2 + kz**2)
    k_eq = 0.04
    pk = np.zeros_like(kmag)
    nz = kmag > 0.0
    pk[nz] = (kmag[nz] / 0.05) / (1.0 + (kmag[nz] / k_eq) ** 2) ** 1.7
    # Normalize variance to reflect cosmology.sigma8
    white_r = rng.normal(size=(n_g, n_g, n_g))
    white_k = np.fft.fftn(white_r)
    field_k = white_k * np.sqrt(pk)
    field_g = np.fft.ifftn(field_k).real
    field_g = field_g / (np.std(field_g) + 1e-12) * (0.9 * cosmology.sigma8)
    # Log-normal positive density field
    ln_density = np.exp(field_g - 0.5 * np.var(field_g))
    ln_probs = ln_density.ravel()
    ln_probs /= ln_probs.sum()

    # 2. Sample host halo masses from a steep power-law HMF (10^11.6 to 10^14.8 h^-1 Msun)
    u = rng.uniform(size=n_halos)
    # Power-law slope dN/dlogM ~ M^-0.85
    m_min_log, m_max_log = 11.6, 14.8
    beta_hmf = 0.85 * np.log(10.0)
    log_m_host = m_min_log - np.log(1.0 - u * (1.0 - np.exp(-beta_hmf * (m_max_log - m_min_log)))) / beta_hmf
    host_mass_cen = 10.0**log_m_host

    # Place halos with mass-dependent bias (higher mass -> stronger preference for dense cells)
    bias_exp = 0.6 + 0.55 * np.clip(log_m_host - 12.0, 0.0, 3.0)
    cell_size = box_size / n_g
    cen_pos = np.empty((n_halos, 3), dtype=np.float64)
    # Group into 4 mass quartiles for fast vectorized biased cell sampling
    quartiles = np.quantile(log_m_host, [0.0, 0.25, 0.5, 0.75, 1.0])
    for q in range(4):
        lo, hi = quartiles[q], quartiles[q + 1]
        mask = (log_m_host >= lo) & (log_m_host <= hi if q == 3 else log_m_host < hi)
        idx_q = np.where(mask)[0]
        if len(idx_q) == 0:
            continue
        b_q = float(np.median(bias_exp[idx_q]))
        p_q = np.power(ln_density.ravel(), b_q)
        p_q /= p_q.sum()
        cells = rng.choice(n_g**3, size=len(idx_q), p=p_q)
        ix, iy, iz = np.unravel_index(cells, (n_g, n_g, n_g))
        jitter = rng.uniform(0.0, cell_size, size=(len(idx_q), 3))
        cen_pos[idx_q, 0] = ix * cell_size + jitter[:, 0]
        cen_pos[idx_q, 1] = iy * cell_size + jitter[:, 1]
        cen_pos[idx_q, 2] = iz * cell_size + jitter[:, 2]

    # Virial radius R_200m and virial velocity V_200m
    rho_m = cosmology.omega_m * RHO_CRIT_0
    r_vir_cen = np.cbrt(3.0 * host_mass_cen / (4.0 * np.pi * 200.0 * rho_m))
    v_vir_cen = np.sqrt(4.30091727e-9 * host_mass_cen / np.maximum(r_vir_cen, 1e-4))
    # Bulk peculiar velocities correlated modestly with density gradient + random
    cen_vel = rng.normal(0.0, 180.0 * cosmology.sigma8, size=(n_halos, 3))
    cen_vpeak = v_vir_cen * (1.15 * np.power(10.0, rng.normal(0.0, 0.05, size=n_halos)))
    cen_vmax = cen_vpeak * rng.uniform(0.92, 1.0, size=n_halos)
    cen_halo_id = np.arange(n_halos, dtype=np.int64)

    # 3. Generate resolved satellites and orphan satellites per host halo
    # Expected satellite counts scale with M_host / 10^12.4
    lam_res = 0.35 * np.power(host_mass_cen / 2.5e12, 0.92)
    lam_orp = 0.25 * np.power(host_mass_cen / 2.5e12, 0.95)
    n_res_per_halo = rng.poisson(np.clip(lam_res, 0.0, 25.0))
    n_orp_per_halo = rng.poisson(np.clip(lam_orp, 0.0, 20.0))

    n_res_tot = int(np.sum(n_res_per_halo))
    n_orp_tot = int(np.sum(n_orp_per_halo))

    def _make_satellites(counts: np.ndarray, is_orphan_flag: bool) -> dict[str, np.ndarray]:
        n_s = int(np.sum(counts))
        if n_s == 0:
            return {
                "pos": np.empty((0, 3)),
                "vel": np.empty((0, 3)),
                "vpeak": np.empty(0),
                "vmax": np.empty(0),
                "is_central": np.empty(0, dtype=bool),
                "is_orphan": np.empty(0, dtype=bool),
                "halo_id": np.empty(0, dtype=np.int64),
                "host_mass": np.empty(0),
                "host_vel": np.empty(0),
                "d_host": np.empty(0),
                "m_sub": np.empty(0),
                "m_peak": np.empty(0),
                "t_infall": np.empty(0),
            }
        parent = np.repeat(np.arange(n_halos), counts)
        # Radial distribution within host R_vir (orphans more centrally concentrated)
        r_frac = rng.beta(1.2 if is_orphan_flag else 1.7, 2.8 if is_orphan_flag else 1.8, size=n_s)
        r_off = np.maximum(0.03, r_frac) * r_vir_cen[parent]
        cos_t = rng.uniform(-1.0, 1.0, size=n_s)
        sin_t = np.sqrt(1.0 - cos_t**2)
        phi = rng.uniform(0.0, 2.0 * np.pi, size=n_s)
        offsets = np.column_stack([r_off * sin_t * np.cos(phi), r_off * sin_t * np.sin(phi), r_off * cos_t])
        s_pos = np.mod(cen_pos[parent] + offsets, box_size)
        sigma_v = (0.75 * v_vir_cen[parent])[:, None]
        s_vel = cen_vel[parent] + rng.normal(0.0, 1.0, size=(n_s, 3)) * sigma_v

        # Subhalo mass fraction M_peak / M_host drawn from power-law
        m_ratio = np.power(10.0, rng.uniform(-2.2, -0.35, size=n_s))
        s_mpeak = host_mass_cen[parent] * m_ratio
        strip_frac = rng.uniform(0.05, 0.35, size=n_s) if is_orphan_flag else rng.uniform(0.25, 0.95, size=n_s)
        s_msub = s_mpeak * strip_frac
        s_vpeak = cen_vpeak[parent] * np.power(m_ratio, 0.31) * np.power(10.0, rng.normal(0.0, 0.06, size=n_s))
        s_vmax = s_vpeak * np.power(strip_frac, 0.25)

        # Infall time in Gyr (orphans typically fell in earlier)
        t_inf = rng.uniform(1.5, 8.5, size=n_s) if is_orphan_flag else rng.uniform(0.2, 8.0, size=n_s)
        # Distance at orphan creation ~ (0.15 - 0.8) * R_vir
        d_h = np.maximum(0.05, rng.uniform(0.15, 0.85, size=n_s) * r_vir_cen[parent])

        return {
            "pos": s_pos,
            "vel": s_vel,
            "vpeak": s_vpeak,
            "vmax": s_vmax,
            "is_central": np.zeros(n_s, dtype=bool),
            "is_orphan": np.full(n_s, is_orphan_flag, dtype=bool),
            "halo_id": cen_halo_id[parent],
            "host_mass": host_mass_cen[parent],
            "host_vel": v_vir_cen[parent],
            "d_host": d_h,
            "m_sub": s_msub,
            "m_peak": s_mpeak,
            "t_infall": t_inf,
        }

    res = _make_satellites(n_res_per_halo, is_orphan_flag=False)
    orp = _make_satellites(n_orp_per_halo, is_orphan_flag=True)

    cat = SubhaloCatalog(
        pos=np.vstack([cen_pos, res["pos"], orp["pos"]]),
        vel=np.vstack([cen_vel, res["vel"], orp["vel"]]),
        vpeak=np.concatenate([cen_vpeak, res["vpeak"], orp["vpeak"]]),
        vmax=np.concatenate([cen_vmax, res["vmax"], orp["vmax"]]),
        is_central=np.concatenate([np.ones(n_halos, dtype=bool), res["is_central"], orp["is_central"]]),
        is_orphan=np.concatenate([np.zeros(n_halos, dtype=bool), res["is_orphan"], orp["is_orphan"]]),
        halo_id=np.concatenate([cen_halo_id, res["halo_id"], orp["halo_id"]]),
        host_mass=np.concatenate([host_mass_cen, res["host_mass"], orp["host_mass"]]),
        host_vel=np.concatenate([v_vir_cen, res["host_vel"], orp["host_vel"]]),
        d_host=np.concatenate([np.zeros(n_halos), res["d_host"], orp["d_host"]]),
        m_sub=np.concatenate([host_mass_cen, res["m_sub"], orp["m_sub"]]),
        m_peak=np.concatenate([host_mass_cen, res["m_peak"], orp["m_peak"]]),
        t_infall=np.concatenate([np.zeros(n_halos), res["t_infall"], orp["t_infall"]]),
        box_size=box_size,
        redshift=redshift,
        cosmology=cosmology,
    )

    # 4. Generate dark matter particles: 55% bound to halos proportional to M_host, 45% field
    n_dm_halo = int(0.55 * n_dm)
    n_dm_field = n_dm - n_dm_halo

    p_halo = host_mass_cen / np.sum(host_mass_cen)
    dm_host = rng.choice(n_halos, size=n_dm_halo, p=p_halo)
    # Approximate NFW radial distribution inside R_vir
    r_dm = r_vir_cen[dm_host] * np.power(rng.uniform(0.01, 1.0, size=n_dm_halo), 1.3)
    ct = rng.uniform(-1.0, 1.0, size=n_dm_halo)
    st = np.sqrt(1.0 - ct**2)
    ph = rng.uniform(0.0, 2.0 * np.pi, size=n_dm_halo)
    dm_halo_pos = np.mod(
        cen_pos[dm_host] + np.column_stack([r_dm * st * np.cos(ph), r_dm * st * np.sin(ph), r_dm * ct]),
        box_size,
    )

    field_cells = rng.choice(n_g**3, size=n_dm_field, p=ln_probs)
    fx, fy, fz = np.unravel_index(field_cells, (n_g, n_g, n_g))
    fj = rng.uniform(0.0, cell_size, size=(n_dm_field, 3))
    dm_field_pos = np.column_stack([fx * cell_size + fj[:, 0], fy * cell_size + fj[:, 1], fz * cell_size + fj[:, 2]])
    dm_pos = np.mod(np.vstack([dm_halo_pos, dm_field_pos]), box_size)

    if compute_b1:
        k_f = 2.0 * np.pi / box_size
        cat = cat.with_individual_bias(
            dm_positions=dm_pos,
            ngrid=max(32, n_g),
            k_min=max(0.008, 0.9 * k_f),
            k_max=min(0.316, 0.8 * np.pi * max(32, n_g) / box_size),
            assignment="ngp",
        )

    return cat, dm_pos
