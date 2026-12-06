"""Luminosity functions and monotone cumulative-density inversion for SHAMe.

Implements:
- Blanton et al. (2001) SDSS r-band Schechter luminosity function
  (used in Contreras et al. 2023, arXiv:2305.09637 Sec. 2.1):
    phi_* = 1.46e-2 h^3 Mpc^-3, M_* = -20.83, alpha = -1.20
- Empirical / tabulated luminosity or stellar mass function support
  (for TNG300 M_r or M_* matching in arXiv:2211.11745).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator


@dataclass(frozen=True)
class SchechterLuminosityFunction:
    """Schechter luminosity function in absolute magnitudes M (for h = 1).

    Phi(M) dM = 0.4 ln(10) phi_* 10^{-0.4(M - M_*)(alpha + 1)}
                * exp(-10^{-0.4(M - M_*)}) dM

    Defaults match Blanton et al. (2001) AJ 121, 2358 (SDSS r*-band at z=0.1).
    """

    phi_star: float = 1.46e-2  # h^3 Mpc^-3
    m_star: float = -20.83  # M_r - 5 log10(h)
    alpha: float = -1.20
    m_bright_min: float = -26.0
    m_faint_max: float = -10.0
    n_grid: int = 4096

    def phi(self, mag: np.ndarray | float) -> np.ndarray:
        """Differential luminosity function Phi(M) [h^3 Mpc^-3 mag^-1]."""
        m = np.asarray(mag, dtype=np.float64)
        x = np.power(10.0, -0.4 * (m - self.m_star))
        return 0.4 * np.log(10.0) * self.phi_star * np.power(x, self.alpha + 1.0) * np.exp(-x)

    def _build_cumulative_grid(self) -> tuple[np.ndarray, np.ndarray]:
        m_grid = np.linspace(self.m_bright_min, self.m_faint_max, self.n_grid)
        phi_grid = self.phi(m_grid)
        # Cumulative number density n(< M) integrating from bright end (-inf) to M
        n_cum = np.concatenate([[0.0], cumulative_trapezoid(phi_grid, m_grid)])
        return m_grid, n_cum

    def cumulative_number_density(self, mag: np.ndarray | float) -> np.ndarray:
        """Cumulative number density n(< M) [h^3 Mpc^-3] brighter than magnitude M."""
        m_grid, n_cum = self._build_cumulative_grid()
        m_arr = np.asarray(mag, dtype=np.float64)
        # Interpolate in log(n_cum) where positive for high accuracy at the bright tail
        pos = n_cum > 0.0
        interp = PchipInterpolator(m_grid[pos], np.log10(n_cum[pos]), extrapolate=True)
        out = np.power(10.0, interp(m_arr))
        return np.where(m_arr <= m_grid[pos][0], 0.0, out)

    def magnitude_from_number_density(self, n_cum_target: np.ndarray | float) -> np.ndarray:
        """Invert n(< M) to obtain absolute magnitude M for given cumulative density n.

        Brighter galaxies have smaller n_cum_target and more negative magnitudes M.
        """
        m_grid, n_cum = self._build_cumulative_grid()
        pos = n_cum > 1e-30
        log_n_grid = np.log10(n_cum[pos])
        m_pos = m_grid[pos]
        # Ensure strictly increasing log_n_grid for PCHIP
        keep = np.concatenate([[True], np.diff(log_n_grid) > 0.0])
        inv = PchipInterpolator(log_n_grid[keep], m_pos[keep], extrapolate=True)
        n_arr = np.asarray(n_cum_target, dtype=np.float64)
        if np.any(n_arr <= 0.0):
            raise ValueError("Target cumulative number densities must be strictly positive.")
        return np.asarray(inv(np.log10(n_arr)), dtype=np.float64)


class TabulatedPropertyFunction:
    """Empirical luminosity or stellar-mass function from sorted samples or a table.

    Supports both:
    - Magnitudes (`higher_is_brighter=False`, e.g. M_r where more negative is brighter)
    - Log stellar mass / luminosity (`higher_is_brighter=True`, e.g. log10(M_*))
    """

    def __init__(
        self,
        cumulative_n: np.ndarray,
        values: np.ndarray,
        higher_is_brighter: bool = False,
    ) -> None:
        cumulative_n = np.asarray(cumulative_n, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        if cumulative_n.ndim != 1 or values.ndim != 1 or len(cumulative_n) != len(values):
            raise ValueError("cumulative_n and values must be 1D arrays of equal length.")
        if np.any(cumulative_n <= 0.0):
            raise ValueError("cumulative_n must be strictly positive.")
        order = np.argsort(cumulative_n)
        self.log_n = np.log10(cumulative_n[order])
        self.values = values[order]
        self.higher_is_brighter = higher_is_brighter
        keep = np.concatenate([[True], np.diff(self.log_n) > 0.0])
        self._inv = PchipInterpolator(self.log_n[keep], self.values[keep], extrapolate=True)

    @classmethod
    def from_sample(
        cls,
        sample_values: np.ndarray,
        box_volume: float,
        higher_is_brighter: bool = False,
    ) -> "TabulatedPropertyFunction":
        """Construct empirical cumulative function from a reference catalog."""
        vals = np.asarray(sample_values, dtype=np.float64)
        if higher_is_brighter:
            sorted_vals = np.sort(vals)[::-1]  # most massive / luminous first
        else:
            sorted_vals = np.sort(vals)  # most negative M_r (brightest) first
        ranks = (np.arange(len(sorted_vals), dtype=np.float64) + 0.5) / box_volume
        return cls(ranks, sorted_vals, higher_is_brighter=higher_is_brighter)

    def value_from_number_density(self, n_cum_target: np.ndarray | float) -> np.ndarray:
        n_arr = np.asarray(n_cum_target, dtype=np.float64)
        if np.any(n_arr <= 0.0):
            raise ValueError("Target cumulative number densities must be strictly positive.")
        return np.asarray(self._inv(np.log10(n_arr)), dtype=np.float64)


# Default Blanton et al. (2001) SDSS r-band Schechter LF used in arXiv:2305.09637
BLANTON_2001_R_BAND = SchechterLuminosityFunction(
    phi_star=1.46e-2,
    m_star=-20.83,
    alpha=-1.20,
)
