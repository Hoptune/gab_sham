"""Individual object-by-object large-scale linear bias estimator (Paranjape et al. 2018).

Implements Eq. (8) of Paranjape, Hahn & Sheth (2018, arXiv:1706.09906) and Eq. (1) of
Contreras, Angulo & Zennaro (2021a, arXiv:2005.03672):

    b_1^i = [ sum_{low k} N_k * (V_box / P_mm(k)) < exp(i k . x_i) delta^*(k) >_k ]
            / [ sum_{low k} N_k ]

Using a single 3D FFT + 3D IFFT, this computes the exact mode-weighted estimator for
arbitrary numbers of objects in milliseconds while preserving the exact mathematical
identity:
    < b_1 >_{h in C} == [ sum_{low k} N_k * P_hm(k | C) / P_mm(k) ] / [ sum_{low k} N_k ]
when using matching grid assignment weights (NGP or CIC).
"""

from __future__ import annotations

import numpy as np


def _assign_density_grid(
    positions: np.ndarray,
    box_size: float,
    ngrid: int,
    assignment: str = "ngp",
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Assign 3D periodic particle positions onto a cubic (ngrid, ngrid, ngrid) mesh."""
    pos = np.mod(np.asarray(positions, dtype=np.float64), box_size)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3).")
    n_obj = pos.shape[0]
    if n_obj == 0:
        raise ValueError("Cannot assign an empty set of positions.")

    w = np.ones(n_obj, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    cell_size = box_size / ngrid
    coords = pos / cell_size
    grid = np.zeros((ngrid, ngrid, ngrid), dtype=np.float64)

    scheme = assignment.lower()
    if scheme == "ngp":
        idx = np.floor(coords).astype(np.int64) % ngrid
        np.add.at(grid, (idx[:, 0], idx[:, 1], idx[:, 2]), w)
    elif scheme == "cic":
        i0 = np.floor(coords).astype(np.int64) % ngrid
        d = coords - np.floor(coords)
        i1 = (i0 + 1) % ngrid
        t = 1.0 - d
        for dx, ix, wx in ((0, i0[:, 0], t[:, 0]), (1, i1[:, 0], d[:, 0])):
            for dy, iy, wy in ((0, i0[:, 1], t[:, 1]), (1, i1[:, 1], d[:, 1])):
                for dz, iz, wz in ((0, i0[:, 2], t[:, 2]), (1, i1[:, 2], d[:, 2])):
                    np.add.at(grid, (ix, iy, iz), w * wx * wy * wz)
    else:
        raise ValueError(f"Unsupported assignment scheme '{assignment}'. Use 'ngp' or 'cic'.")

    return grid


def _interpolate_field(
    field: np.ndarray,
    positions: np.ndarray,
    box_size: float,
    assignment: str = "ngp",
) -> np.ndarray:
    """Evaluate a 3D periodic grid field at particle positions using NGP or CIC weights."""
    ngrid = field.shape[0]
    pos = np.mod(np.asarray(positions, dtype=np.float64), box_size)
    coords = pos / (box_size / ngrid)
    scheme = assignment.lower()

    if scheme == "ngp":
        idx = np.floor(coords).astype(np.int64) % ngrid
        return field[idx[:, 0], idx[:, 1], idx[:, 2]].copy()
    if scheme == "cic":
        i0 = np.floor(coords).astype(np.int64) % ngrid
        d = coords - np.floor(coords)
        i1 = (i0 + 1) % ngrid
        t = 1.0 - d
        out = np.zeros(pos.shape[0], dtype=np.float64)
        for ix, wx in ((i0[:, 0], t[:, 0]), (i1[:, 0], d[:, 0])):
            for iy, wy in ((i0[:, 1], t[:, 1]), (i1[:, 1], d[:, 1])):
                for iz, wz in ((i0[:, 2], t[:, 2]), (i1[:, 2], d[:, 2])):
                    out += field[ix, iy, iz] * (wx * wy * wz)
        return out
    raise ValueError(f"Unsupported assignment scheme '{assignment}'. Use 'ngp' or 'cic'.")


def compute_bias_field(
    dm_positions: np.ndarray,
    box_size: float,
    ngrid: int = 128,
    k_min: float = 0.008,
    k_max: float = 0.316,
    n_kbins: int | None = None,
    assignment: str = "ngp",
    dm_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute the 3D real-space individual bias field b_1(x) on an ngrid^3 mesh.

    Parameters
    ----------
    dm_positions : ndarray of shape (N_dm, 3)
        Dark matter particle positions in [0, box_size) [h^-1 Mpc].
    box_size : float
        Cubic periodic box length L_box [h^-1 Mpc].
    ngrid : int
        Mesh resolution per side (Contreras et al. 2021a use 256 for 205-512 h^-1 Mpc boxes).
    k_min, k_max : float
        Minimum and maximum Fourier wavenumber [h Mpc^-1] averaged over.
        Contreras et al. (2021a) use [0.008, 0.316].
    n_kbins : int, optional
        Number of spherical k-shells between k_min and k_max for P_mm(k) estimation.
        Defaults to linear shells of width Delta k = 2 pi / L_box (fundamental mode).
    assignment : {'ngp', 'cic'}
        Mass assignment scheme (Contreras et al. 2021a use 'ngp'; Paranjape et al. 2018 use 'cic').
    dm_weights : ndarray, optional
        Optional particle weights.

    Returns
    -------
    b1_grid : ndarray of shape (ngrid, ngrid, ngrid)
        Real-space bias field; evaluating at object positions via matching scheme gives b_1^i.
    k_centers : ndarray
        Mean wavenumber of each non-empty spherical shell in [k_min, k_max].
    pk_mm : ndarray
        Measured matter power spectrum P_mm(k) [h^-3 Mpc^3] in each shell.
    n_modes : ndarray
        Number of Fourier modes N_k in each shell.
    """
    rho = _assign_density_grid(dm_positions, box_size, ngrid, assignment=assignment, weights=dm_weights)
    mean_rho = np.mean(rho)
    if mean_rho <= 0.0:
        raise ValueError("Dark matter density field has non-positive mean.")
    delta_x = rho / mean_rho - 1.0

    # DFT convention matching Paranjape+2018 Eq. (4): delta(k) = (1/N_g^3) sum_x delta(x) exp(-i k.x)
    # Note: sign of exponent is immaterial because delta(x) is real => delta^*(k) = delta(-k).
    n_cells = float(ngrid**3)
    delta_k = np.fft.fftn(delta_x) / n_cells
    v_box = float(box_size**3)

    kf = 2.0 * np.pi / box_size
    freq = np.fft.fftfreq(ngrid, d=box_size / ngrid) * (2.0 * np.pi)
    kx, ky, kz = np.meshgrid(freq, freq, freq, indexing="ij")
    k_mag = np.sqrt(kx**2 + ky**2 + kz**2)

    if n_kbins is None:
        n_kbins = max(1, int(np.round((k_max - k_min) / kf)))
    k_edges = np.linspace(k_min, k_max, n_kbins + 1)

    p_k_full = np.zeros_like(k_mag, dtype=np.float64)
    in_range = np.zeros_like(k_mag, dtype=bool)

    k_centers_list: list[float] = []
    pk_list: list[float] = []
    nmodes_list: list[int] = []

    power_3d = v_box * (delta_k.real**2 + delta_k.imag**2)

    for b in range(n_kbins):
        lo = k_edges[b]
        hi = k_edges[b + 1]
        if b == n_kbins - 1:
            mask = (k_mag >= lo) & (k_mag <= hi) & (k_mag > 0.0)
        else:
            mask = (k_mag >= lo) & (k_mag < hi) & (k_mag > 0.0)
        count = int(np.sum(mask))
        if count == 0:
            continue
        pk_shell = float(np.mean(power_3d[mask]))
        if pk_shell <= 0.0:
            continue
        p_k_full[mask] = pk_shell
        in_range |= mask
        k_centers_list.append(float(np.mean(k_mag[mask])))
        pk_list.append(pk_shell)
        nmodes_list.append(count)

    total_modes = int(np.sum(nmodes_list))
    if total_modes == 0:
        raise ValueError(
            f"No Fourier modes found in [{k_min}, {k_max}] h/Mpc for box_size={box_size}, ngrid={ngrid} "
            f"(k_f={kf:.5f}, k_nyq={np.pi * ngrid / box_size:.5f})."
        )

    # Construct Fourier-filtered bias field:
    # Since np.fft.ifftn(F)(x) = (1/N_cells) sum_k F(k) exp(+i k.x),
    # and delta_k = (1/N_cells) sum_x delta(x) exp(-i k.x),
    # setting F(k) = (N_cells / N_tot) * (V_box / P_mm(k)) * delta_k  gives:
    # ifftn(F)(x) = (1 / N_tot) sum_{k in band} (V_box / P_mm(k)) delta(k) exp(+i k.x)
    #             = (1 / N_tot) sum_{k in band} (V_box / P_mm(k)) delta^*(k) exp(-i k.x)
    # Using real symmetry k <-> -k, exp(+i k.x) delta^*(k) sums identically to exp(-i k.x) delta^*(k)!
    # Wait: let's match Paranjape+2018's exact convention:
    # dH(k) = (1/N_h) sum_h sum_x theta(x, x_h) exp(-i k.x), so
    # P_hm(k) = V_box < dH(k) delta^*(k) >_k = (V_box / N_h) sum_h < theta_k(x_h) delta^*(k) >_k
    # where sum_x theta(x, x_h) exp(-i k.x) * delta^*(k) == sum_x theta(x, x_h) * [exp(+i k.x) delta(k)]^*
    # Taking real part: Re[ exp(-i k.x) delta^*(k) ] = Re[ exp(+i k.x) delta(k) ]!
    # Therefore ifftn( (N_cells / N_tot) * (V_box / P_mm(k)) * delta_k ) is EXACT!
    filt_k = np.zeros_like(delta_k, dtype=np.complex128)
    filt_k[in_range] = (n_cells / float(total_modes)) * (v_box / p_k_full[in_range]) * delta_k[in_range]
    b1_grid = np.fft.ifftn(filt_k).real

    return (
        b1_grid,
        np.asarray(k_centers_list, dtype=np.float64),
        np.asarray(pk_list, dtype=np.float64),
        np.asarray(nmodes_list, dtype=np.int64),
    )


def compute_individual_bias(
    object_positions: np.ndarray,
    dm_positions: np.ndarray,
    box_size: float,
    ngrid: int = 128,
    k_min: float = 0.008,
    k_max: float = 0.316,
    n_kbins: int | None = None,
    assignment: str = "ngp",
    dm_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute Paranjape+2018 individual object-by-object linear bias b_1 for each object.

    Parameters
    ----------
    object_positions : ndarray of shape (N_obj, 3)
        Positions of halos/subhalos/galaxies in [0, box_size) [h^-1 Mpc].
    dm_positions : ndarray of shape (N_dm, 3)
        Dark matter particle positions in [0, box_size) [h^-1 Mpc].
    box_size : float
        Cubic periodic box length [h^-1 Mpc].
    ngrid : int
        3D mesh resolution per side.
    k_min, k_max : float
        Wavenumber range [h Mpc^-1] for bias averaging.
    n_kbins : int, optional
        Number of spherical k-shells.
    assignment : {'ngp', 'cic'}
        Grid assignment & interpolation scheme.
    dm_weights : ndarray, optional
        Optional weights for dark matter particles.

    Returns
    -------
    b1 : ndarray of shape (N_obj,)
        Individual large-scale linear bias for each object.
    """
    b1_grid, _, _, _ = compute_bias_field(
        dm_positions=dm_positions,
        box_size=box_size,
        ngrid=ngrid,
        k_min=k_min,
        k_max=k_max,
        n_kbins=n_kbins,
        assignment=assignment,
        dm_weights=dm_weights,
    )
    return _interpolate_field(b1_grid, object_positions, box_size, assignment=assignment)
