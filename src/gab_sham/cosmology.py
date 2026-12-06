"""Cosmological parameters, background functions, and BOSS/TNG300 sample presets.

Follows exact definitions and parameter tables from:
- Contreras et al. (2023a), arXiv:2211.11745 (TNG300 Planck15 cosmology)
- Contreras, Chaves-Montero & Angulo (2023), arXiv:2305.09637 Table 1 (Planck & Low S8)
- Amon et al. (2023), arXiv:2202.07440 (BOSS LOWZ/CMASS redshift bins & radial bins)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

# Physical constants in cosmological h-units:
# G in (h^-1 Mpc) * (km/s)^2 / (h^-1 Msun)  ==  Mpc * (km/s)^2 / Msun
G_ASTRO: float = 4.3009172706e-9
# Critical density rho_crit,0 = 3 H0^2 / (8 pi G) in h^2 Msun Mpc^-3
RHO_CRIT_0: float = 2.77536627e11
# Conversion: 1 Mpc / (km/s) in Gyr  (3.085677581491367e19 km / (1 km/s) / 3.15576e16 s/Gyr)
MPC_PER_KMS_IN_GYR: float = 977.7922216807891
# Hubble time 1 / H_0 = 1 / (100 h km/s/Mpc) in h^-1 Gyr
HUBBLE_TIME_H_GYR: float = MPC_PER_KMS_IN_GYR / 100.0  # 9.7779222168 h^-1 Gyr


@dataclass(frozen=True)
class Cosmology:
    """Flat wCDM/LambdaCDM cosmology matching Table 1 of arXiv:2305.09637."""

    name: str
    sigma8: float
    omega_m: float
    omega_b: float
    h: float
    n_s: float = 0.967
    w0: float = -1.0
    wa: float = 0.0
    m_nu: float = 0.0

    @property
    def omega_de(self) -> float:
        return 1.0 - self.omega_m

    @property
    def s8(self) -> float:
        """Amplitude of matter fluctuations S_8 = sigma_8 * (Omega_m / 0.3)^0.5."""
        return float(self.sigma8 * np.sqrt(self.omega_m / 0.3))

    def e_z(self, z: float) -> float:
        """Dimensionless Hubble parameter E(z) = H(z) / H_0 for flat LambdaCDM."""
        zp1 = 1.0 + z
        if self.w0 == -1.0 and self.wa == 0.0:
            de_factor = 1.0
        else:
            a = 1.0 / zp1
            de_factor = (a ** (-3.0 * (1.0 + self.w0 + self.wa))) * np.exp(
                -3.0 * self.wa * (1.0 - a)
            )
        return float(np.sqrt(self.omega_m * zp1**3 + self.omega_de * de_factor))

    def hubble_km_s_mpc(self, z: float) -> float:
        """Hubble rate H(z) in km s^-1 Mpc^-1."""
        return 100.0 * self.h * self.e_z(z)

    def hubble_h_km_s_mpc(self, z: float) -> float:
        """Hubble rate H(z) in h km s^-1 Mpc^-1 (i.e. 100 * E(z))."""
        return 100.0 * self.e_z(z)

    def t_dyn_gyr(self, z: float) -> float:
        """Halo dynamical time t_dyn = 0.1 / H(z) in Gyr (arXiv:2211.11745 Sec. 2.3)."""
        return 0.1 * HUBBLE_TIME_H_GYR / (self.h * self.e_z(z))

    def rsd_factor(self, z: float) -> float:
        """Factor converting peculiar velocity [km/s] to comoving LOS shift [h^-1 Mpc].

        Delta s_parallel = v_parallel / (a H(z)) = (1 + z) * v_parallel / (100 * E(z)).
        """
        return (1.0 + z) / self.hubble_h_km_s_mpc(z)

    def rho_m_comoving(self) -> float:
        """Comoving mean matter density Omega_m * rho_crit,0 in h^2 Msun Mpc^-3."""
        return self.omega_m * RHO_CRIT_0

    def rho_m_lensing_units(self) -> float:
        """Comoving mean matter density in (h Msun pc^-2) / (h^-1 Mpc).

        Since 1 Mpc = 10^6 pc, 1 Mpc^-2 = 10^-12 pc^-2, so:
        rho_m [h^2 Msun Mpc^-3] * (1 h^-1 Mpc) = rho_m * 10^-12 [h Msun pc^-2].
        """
        return self.rho_m_comoving() * 1e-12


# Exact cosmologies from Table 1 of arXiv:2305.09637 and Sec. 2.1 of arXiv:2211.11745
PLANCK_2305 = Cosmology(
    name="Planck",
    sigma8=0.810,
    omega_m=0.310,
    omega_b=0.049,
    h=0.677,
    n_s=0.967,
)

LOW_S8_2305 = Cosmology(
    name="Low S8",
    sigma8=0.754,
    omega_m=0.305,
    omega_b=0.047,
    h=0.682,
    n_s=0.965,
)

TNG300_PLANCK15 = Cosmology(
    name="TNG300-Planck15",
    sigma8=0.8159,
    omega_m=0.3089,
    omega_b=0.0486,
    h=0.6774,
    n_s=0.9667,
)


@dataclass(frozen=True)
class GalaxySampleConfig:
    """Configuration for a target BOSS or TNG300 galaxy sample."""

    name: str
    z_min: float
    z_max: float
    z_eff: float
    number_density: float  # h^3 Mpc^-3
    pi_max: float  # h^-1 Mpc
    r_min_ggl: float = 0.6  # h^-1 Mpc (baryonic safety cut)
    r_min_gc: float = 0.05  # h^-1 Mpc


# Exact BOSS samples from arXiv:2305.09637 Sec. 2.3 & Amon et al. (2023)
BOSS_SAMPLES: dict[str, GalaxySampleConfig] = {
    "LOWZ_L1": GalaxySampleConfig(
        name="LOWZ_L1",
        z_min=0.15,
        z_max=0.31,
        z_eff=0.240,
        number_density=3.26e-4,
        pi_max=100.0,
    ),
    "LOWZ_L2": GalaxySampleConfig(
        name="LOWZ_L2",
        z_min=0.31,
        z_max=0.43,
        z_eff=0.364,
        number_density=3.26e-4,
        pi_max=100.0,
    ),
    "CMASS_C1": GalaxySampleConfig(
        name="CMASS_C1",
        z_min=0.43,
        z_max=0.54,
        z_eff=0.496,
        number_density=3.01e-4,
        pi_max=100.0,
    ),
    "CMASS_C2": GalaxySampleConfig(
        name="CMASS_C2",
        z_min=0.54,
        z_max=0.70,
        z_eff=0.592,
        number_density=3.01e-4,
        pi_max=100.0,
    ),
}

# Amon et al. (2023) Sec. 4.2 default radial bins: 17 log bins from 0.05 to 50 h^-1 Mpc
def default_boss_rp_bins(
    r_min: float = 0.05, r_max: float = 50.0, n_bins: int = 17
) -> np.ndarray:
    """Logarithmic projected radius bin edges [h^-1 Mpc] matching Amon et al. (2023)."""
    return np.geomspace(r_min, r_max, n_bins + 1)
