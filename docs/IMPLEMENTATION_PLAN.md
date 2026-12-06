# Comprehensive Implementation & Testing Plan: Reproducing Contreras et al. (2023) SHAMe Inference (`arXiv:2305.09637`)

## 1. Scientific Goal & Scope

The objective of `gab_sham` is to provide a faithful, modular, fast, and thoroughly verified Python implementation of the **Subhalo Abundance Matching extended (SHAMe)** model introduced in Contreras et al. (2021a, 2021c, 2023a [`arXiv:2211.11745`]) and applied in Contreras, Chaves-Montero & Angulo (2023 [`arXiv:2305.09637`]) to jointly infer galaxy-halo connection parameters, galaxy assembly bias (GAB), and halo occupation distributions (HOD) from SDSS-III BOSS galaxy clustering (GC) and galaxy-galaxy lensing (GGL) data.

---

## 2. Exact Mathematical & Algorithmic Architecture

### Module 1: `gab_sham.cosmology`
- Flat $\Lambda$CDM background cosmology helper providing:
  - Presets matching `2305.09637` Table 1 & `2211.11745`:
    - `PLANCK_2305`: $\sigma_8=0.810$, $\Omega_m=0.310$, $\Omega_b=0.049$, $h=0.677$, $n_s=0.967$, $S_8=0.823$
    - `LOW_S8_2305`: $\sigma_8=0.754$, $\Omega_m=0.305$, $\Omega_b=0.047$, $h=0.682$, $n_s=0.965$, $S_8=0.760$
    - `TNG300_PLANCK15`: $\sigma_8=0.8159$, $\Omega_m=0.3089$, $\Omega_b=0.0486$, $h=0.6774$, $n_s=0.9667$
  - BOSS sample definitions (`Amon:2023` & `2305.09637` Sec. 2.3):
    - `LOWZ_L1`: $z \in [0.15, 0.31]$, $z_{\rm med}=0.240$, $n = 3.26\times 10^{-4}\,h^3\mathrm{Mpc}^{-3}$
    - `LOWZ_L2` (primary): $z \in [0.31, 0.43]$, $z_{\rm med}=0.364$, $n = 3.26\times 10^{-4}\,h^3\mathrm{Mpc}^{-3}$
    - `CMASS_C1`: $z \in [0.43, 0.54]$, $z_{\rm med}=0.496$, $n = 3.01\times 10^{-4}\,h^3\mathrm{Mpc}^{-3}$
    - `CMASS_C2`: $z \in [0.54, 0.70]$, $z_{\rm med}=0.592$, $n = 3.01\times 10^{-4}\,h^3\mathrm{Mpc}^{-3}$
  - Exact $E(z)$, $H(z)$, halo dynamical time $t_{\rm dyn}(z) = 0.1 / H(z)$ [Gyr], comoving critical density $\rho_{\rm crit,0} = 2.77536627\times 10^{11}\,h^2 M_\odot\mathrm{Mpc}^{-3}$, and RSD velocity-to-comoving conversion factor $1 / [a H(z)]$ [$h^{-1}\mathrm{Mpc}/(\mathrm{km\,s}^{-1})$].

### Module 2: `gab_sham.catalog`
- Standardized `SubhaloCatalog` dataclass supporting periodic N-body snapshots (Gadget/L-Gadget3/SUBFIND + orphan tracker, Rockstar/ConsistentTrees, or HDF5/NPZ files):
  - Coordinates `pos` $(N,3)$ [$h^{-1}\mathrm{Mpc}$], velocities `vel` $(N,3)$ [$\mathrm{km\,s}^{-1}$]
  - Subhalo velocity proxies `vpeak`, `vmax` [$\mathrm{km\,s}^{-1}$]
  - Hierarchy flags `is_central`, `is_orphan`, `halo_id`
  - Host & orbital/stripping properties: `host_mass` ($M_{\rm host}$), `host_vel` ($V_{\rm host}$), `d_host`, `m_sub`, `m_peak`, `t_infall` [Gyr]
  - Precomputed individual large-scale bias `b1` (optional; computed automatically via `gab_sham.bias`)
- Includes a physically motivated synthetic periodic catalog generator (`generate_synthetic_catalog`) with log-normal / NFW-clustered halos, realistic central/satellite/orphan hierarchies, host-halo correlations with a Gaussian/log-normal large-scale density field, and diluted dark matter particles—enabling fast deterministic unit, integration, and end-to-end MCMC recovery tests without requiring TB-scale N-body snapshots.

### Module 3: `gab_sham.bias` (Paranjape et al. 2018 & Contreras et al. 2021a)
- Exact object-by-object linear bias estimator:
  $$b_{1,i} = \frac{\sum_{k \in [k_{\min}, k_{\max}]} N_k \, b_{1,i}(k)}{\sum_{k \in [k_{\min}, k_{\max}]} N_k}, \qquad b_{1,i}(k) = \frac{V_{\rm box}}{P_{\rm mm}(k)} \left\langle e^{i\mathbf{k}\cdot\mathbf{x}_i}\delta^*(\mathbf{k})\right\rangle_k$$
- Implemented via 3D NGP or CIC mass assignment on an $N_g^3$ mesh (default $256^3$ for full boxes; configurable), 3D FFT $\delta(\mathbf{k})$, spherical-shell $P_{\rm mm}(k)$, and exact Fourier-filtered inverse FFT field $b_1(\mathbf{x})$ evaluated at object positions using matching NGP/CIC interpolation weights.
- Supports both halo-level assignment (assigning host halo's $b_1$ to its subhalos) and direct subhalo-level evaluation; Contreras et al. (2021a) confirmed both yield identical results.

### Module 4: `gab_sham.luminosity` (Blanton et al. 2001 & Empirical LF)
- Analytical Schechter $r$-band luminosity function (`Blanton2001LuminosityFunction`):
  $$\Phi(M) = 0.4\ln(10)\,\phi_*\,10^{-0.4(M-M_*)(\alpha+1)}\exp\left[-10^{-0.4(M-M_*)}\right]$$
  with $\phi_* = 1.46\times 10^{-2}\,h^3\mathrm{Mpc}^{-3}$, $M_* = -20.83$, $\alpha = -1.20$.
- Fast monotone spline inversion of cumulative number density $n(< M_r) = \int_{-\infty}^{M_r} \Phi(M)\,dM$ to map ranked $V_{\rm peak}$ subhaloes directly to $M_r$.
- Empirical tabulated luminosity / stellar mass function support (for TNG300 $M_r$ or $M_*$ matching in `2211.11745`).

### Module 5: `gab_sham.shame` (Core 5-Parameter SHAMe Engine)
Parameters: `SHAMeParams(sigma_lum, log10_t_merger, f_k_cen_plus_sat, f_k_cen_minus_sat, beta_lum_tdyn)` (or dimensionless `beta_lum`).
Exact execution pipeline:
1. **Orphan Dynamical Friction Filter**:
   Compute modified Binney & Tremaine (1987) timescale:
   $$t_{\rm d.f.} = \frac{1.17\,t_{\rm merger}\,d_{\rm host}^2\,V_{\rm host}\,(M_{\rm host}/10^{13}\,h^{-1}M_\odot)^{1/2}}{G\,\ln(M_{\rm host}/M_{\rm sub} + 1)\,M_{\rm sub}}$$
   Keep orphan subhalos satisfying $t_{\rm infall} \le t_{\rm d.f.}$.
2. **Satellite Luminosity Attenuation / Disruption Filter**:
   - Default (`2211.11745`, `2305.09637`): Remove satellites with $t_{\rm infall} > \beta_{\rm lum} t_{\rm dyn}$ (configurable whether applied to resolved satellites only or all satellites).
   - Optional (`2012.06596`): Mass-stripping mode removing resolved satellites with $M_{\rm sub} < f_s M_{\rm peak}$.
3. **Abundance Matching + Scatter**:
   Rank surviving subhalos by $V_{\rm peak}$ descending, assign $M_{r,\mathrm{AM}}$ via cumulative LF $n(< M_r) = (\mathrm{rank} + 0.5)/V_{\rm box}$, and add Gaussian scatter $M_{r,\mathrm{scat}} = M_{r,\mathrm{AM}} + \mathcal{N}(0, \sigma_{\rm lum}^2)$.
4. **Tunable Galaxy Assembly Bias (Contreras et al. 2021a)**:
   Compute $f_{\rm k,cen} = f_{\rm k,cen+sat} + f_{\rm k,cen-sat}$ and $f_{\rm k,sat} = f_{\rm k,cen+sat} - f_{\rm k,cen-sat}$ (clipped to $[-1, 1]$).
   Independently for centrals and satellites, within narrow bins of $\log_{10} V_{\rm peak}$:
   - Sort objects by $b_1$ ascending ($f_k > 0$) or descending ($f_k < 0$).
   - Normalized rank $g_k = i / N$.
   - Perturbed rank $g_k' \sim \mathcal{U}(\max(g_k - f_k', 0), \min(g_k + f_k', 1))$ with $f_k' = 1 - |f_k|$ (or uniform random permutation for $f_k = 0$).
   - Reassign the bin's exact multiset of $M_{r,\mathrm{scat}}$ values ordered from faintest to brightest according to increasing $g_k'$.
5. **Fixed Number Density Selection**:
   Select the $N_{\rm target} = \mathrm{round}(n_{\rm target} V_{\rm box})$ brightest galaxies (smallest $M_r$).
- Supports averaging over `n_realizations` (e.g., 2 realizations per parameter point as in `2305.09637` Sec. 3.2) to reduce stochastic scatter noise.

### Module 6: `gab_sham.observables` (GC & GGL Estimators)
- **Projected correlation function $w_p(r_p)$**:
  - Uses `Corrfunc.theory.wp` (when available) or exact periodic `scipy.spatial.cKDTree` pair counting fallback.
  - Supports RSD along each of the 3 coordinate axes ($x, y, z$) and averages over all 3 LOS directions.
  - Configurable $\pi_{\max}$ ($100\,h^{-1}\mathrm{Mpc}$ for BOSS, $30\,h^{-1}\mathrm{Mpc}$ for TNG300) and radial bin edges (default Amon+2023 17 log bins from $0.05$ to $50\,h^{-1}\mathrm{Mpc}$).
- **Redshift-space multipoles $\xi_0(s), \xi_2(s), \xi_4(s)$**:
  - Uses `Corrfunc.theory.DDsmu` (or periodic KD-tree fallback) with Legendre integration over $\mu \in [0, 1]$, averaged over 3 LOS axes.
- **Galaxy-galaxy lensing excess surface density $\Delta\Sigma(r_\perp)$**:
  - Uses `Corrfunc.theory.DDrppi` (or periodic KD-tree fallback) between galaxies and subsampled DM particles within $|r_\parallel| \le r_\parallel^{\max}$, with an exact inner core bin $[0, r_{\min}]$ so $\overline{\Sigma}(\le r_\perp)$ has **zero** inner truncation bias and uniform background cancels identically:
    $$\Delta\Sigma(r_{\perp,i}) = \overline{\Sigma}_{\rm raw}(\le r_{\perp,i}) - \Sigma_{\rm raw}(r_{\mathrm{in},i}, r_{\mathrm{out},i})$$
  - Averaged over all 3 LOS coordinate axes; output in comoving $h\,M_\odot\,\mathrm{pc}^{-2}$.
- **Covariance Matrix Utilities**:
  - Sub-volume / jackknife covariance builder (matching `2211.11745` Sec. 3.2, with optional 5% diagonal fractional floor) and diagonal BOSS error vector loader (`2305.09637` Sec. 3.3).

### Module 7: `gab_sham.emulator` (Neural Network Emulator)
- Separate feed-forward MLPs for each summary statistic matching `2211.11745` / `2305.09637`:
  - $w_p$ (and $\xi_0$): 2 hidden layers × 200 ReLU units
  - $\Delta\Sigma$ (and $\xi_2$): 3 hidden layers × 200 ReLU units
  - Adam optimizer ($\mathrm{lr}=10^{-3}$), MSE loss, 90%/10% train/val split, standardized inputs & target scaling (log-transform for strictly positive $w_p, \Delta\Sigma$ or z-score standardization).
- Latin Hypercube / Sobol design generator for training set sampling over the 5D SHAMe prior cube (`n_samples` configurable, default 10,000 for BOSS production, 2 realizations per point).
- Trained weights exported to pure-NumPy `.npz` format for ultra-fast batched evaluation during MCMC (100,000 evaluations in $<0.2\,\mathrm{s}$ on CPU) with optional Keras/PyTorch/scikit-learn training backends.

### Module 8: `gab_sham.inference` (MCMC, PSO & Lensing-is-Low Metric)
- **Likelihood & Priors**:
  - Flat priors matching `2305.09637` Eq. (9) or `2211.11745` Eq. (7).
  - Radial scale masks (`r_min_gc`, `r_min_ggl = 0.6` $h^{-1}\mathrm{Mpc}$).
  - Supports GC-only (`w_p`, or `w_p + xi_0 + xi_2`) and joint GC+GGL (`w_p + DeltaSigma`, etc.) fits, plus fixed-assembly-bias (`f_k = 0`) ablation runs (reproducing Fig. 6 of `2305.09637`).
- **MCMC (`emcee`)**:
  - Vectorized `EnsembleSampler` (`vectorize=True`) exploiting fast batched emulator calls.
  - Production config matching `2305.09637`: 1,000 walkers, 20,000 steps, 1,000 burn-in (fully configurable for fast tests).
  - Extracts global best-fit ($\min \chi^2$), median/16–84% percentiles, and the **top 3.7% highest-likelihood chain samples** (5D $1\sigma$ credible volume $\chi^2_5(1) = 0.03743$) as used for Figs. 3, 7, 8 and Table 2 of `2305.09637`.
- **PSO (`PSOBACCO`-compatible optimizer)**:
  - Clean inertia-weighted Particle Swarm Optimizer for rapid $\chi^2$ minimization on TNG300 / BOSS-TNG test cases (`2305.09637` Sec. 3.3 & 4).
- **Lensing-is-Low Ratio $A$ (`2305.09637` Eq. 11)**:
  - Computes inverse-variance weighted mean $A$, weighted standard deviation $\sigma_A$, and unweighted mean over all fitted GGL bins ($r_\perp > 0.6\,h^{-1}\mathrm{Mpc}$).

### Module 9: `gab_sham.diagnostics` (Post-Inference Science Products)
- **Croton+2007 Shuffling & Galaxy Assembly Bias**:
  - Shuffles entire halo galaxy populations among halos in 0.1 dex $\log_{10} M_{\rm host}$ bins while preserving satellite offsets $\Delta\mathbf{x}$ with periodic wrapping.
  - Computes $\xi_{\rm orig}(r) / \xi_{\rm shuf}(r)$ averaged over $N_{\rm shuf}$ shuffles (and across MCMC draws) to reproduce Fig. 7 of `2305.09637` and Fig. 6 of `2211.11745`.
- **HOD Computation, HMF Alignment & Zheng+2005 Fitting**:
  - Computes binned $\langle N_{\rm cen}(M_h)\rangle$, $\langle N_{\rm sat}(M_h)\rangle$, $\langle N_{\rm tot}(M_h)\rangle$.
  - Cumulative HMF abundance-matching mass mapping (`align_halo_masses_by_hmf`) to compare Low-$S_8$ and Planck HODs (`2305.09637` Fig. 8 right panel) or TNG300 vs. TNG300-mimic (`2211.11745` Fig. 5).
  - Non-linear least squares fit to Zheng et al. (2005) 5-parameter HOD ($\log M_{\min}, \sigma_{\log M}, \log M_{\rm cut}, \log M_1, \alpha$) reproducing Table 2 of `2305.09637`.
- **$V_{\max}$ Completeness**:
  - Computes ratio of selected galaxy $V_{\max}$ distribution to parent subhalo $V_{\max}$ distribution (`2305.09637` Fig. 2).

### Module 10: `gab_sham.data` & End-to-End CLI Scripts (`scripts/`)
- Structured I/O for Amon et al. (2023) BOSS data vectors (`w_p`, `DeltaSigma`, errors, radial bins) and simulation subhalo/DM HDF5/NPZ catalogs.
- Reproducible pipeline scripts:
  1. `scripts/build_training_set.py` — Precompute $b_1$, sample 5D SHAMe parameter space (LHS), run SHAMe + `Corrfunc` GC/GGL measurements (parallelizable over MPI/multiprocessing).
  2. `scripts/train_emulator.py` — Train & validate separate $w_p$ and $\Delta\Sigma$ MLPs; report % validation error vs. radial scale.
  3. `scripts/run_boss_inference.py` — Run `emcee` MCMC for Planck & Low-$S_8$ cosmologies (GC-only, GC+GGL, and $f_k=0$ ablation), compute $A$, and run direct simulation post-processing for GAB ($\xi/\xi_{\rm shuf}$) and Zheng+2005 HODs.
  4. `scripts/run_synthetic_demo.py` — Self-contained end-to-end demonstration reproducing the full `2305.09637` inference workflow on synthetic Planck & Low-$S_8$ mocks.

---

## 3. Comprehensive 4-Tier Testing & Verification Pipeline

### Tier 1: Unit & Mathematical Invariant Tests (`tests/test_unit_*.py`)
1. **Cosmology & Luminosity Function (`test_cosmology_and_lf.py`)**:
   - Verify $S_8 = \sigma_8 (\Omega_m / 0.3)^{0.5}$ matches Table 1 of `2305.09637` (`0.823` Planck, `0.760` Low-$S_8$).
   - Verify $t_{\rm dyn}(z=0) \approx 1.44\,\mathrm{Gyr}$ for TNG300 ($h=0.6774$).
   - Verify Blanton+2001 cumulative LF $n(< M_r)$ matches numerical quadrature (`scipy.integrate.quad`) to $<10^{-6}$ relative error and round-trips through spline inversion $M_r(n(< M_r)) = M_r$.
2. **Paranjape+2018 Individual Bias (`test_bias.py`)**:
   - Verify FFT-based $b_1(\mathbf{x})$ matches brute-force mode-sum Eq. (8) of Paranjape+2018 to $<10^{-10}$.
   - Verify exact mathematical identity: for any subset of haloes $\mathcal{C}$, $\langle b_1 \rangle_{\mathcal{C}} \equiv \sum_s N_s [P_{\rm hm}(k_s)/P_{\rm mm}(k_s)] / \sum_s N_s$ to machine precision!
   - Verify haloes placed in overdense peaks have higher $b_1$ than haloes in voids.
3. **SHAMe Core Invariants (`test_shame.py`)**:
   - Exact number density conservation: $|N_{\rm sel} - \mathrm{round}(n_{\rm target} V_{\rm box})| = 0$.
   - Exact satellite fraction conservation across all $f_{\rm k,cen}, f_{\rm k,sat} \in [-1, 1]$ at fixed scatter realization!
   - Exact multiset conservation of $M_r$ in every $V_{\rm peak}$ bin after assembly bias swapping.
   - Monotonic Spearman rank correlation between $b_1$ and $-M_r$ within $V_{\rm peak}$ bins: $\rho = +1$ at $f_k = +1$, $\rho \approx 0$ at $f_k = 0$, $\rho = -1$ at $f_k = -1$.
   - Limiting behavior of $t_{\rm merger}$: $\log_{10} t_{\rm merger} \to -\infty$ removes all orphans; $\log_{10} t_{\rm merger} \to +\infty$ keeps all orphans.
   - Limiting behavior of $\beta_{\rm lum}$: $\beta_{\rm lum} = 0$ removes all satellites with $t_{\rm infall} > 0$; $\beta_{\rm lum} \to \infty$ retains all satellites.
   - Zero-scatter invariance: when $\sigma_{\rm lum} = 0$, assembly bias swapping has negligible effect on selected galaxies (matches `2305.09637` Sec. 2.1 remark).
4. **Observables Accuracy (`test_observables.py`)**:
   - Cross-check `Corrfunc` backend vs. periodic `cKDTree` fallback on identical boxes for $w_p(r_p)$, $\xi_0(s)$, $\xi_2(s)$, and $\Delta\Sigma(r_\perp)$ to $<10^{-10}$!
   - Analytic verification of $\Delta\Sigma(r_\perp)$ on a single synthetic halo with known 3D power-law density profile $\rho(r) \propto r^{-2}$ (SIS: $\Delta\Sigma(r_\perp) = \Sigma(r_\perp) \propto r_\perp^{-1}$) and NFW profile.
   - Verify periodic boundary wrapping across box edges ($x \approx 0$ and $x \approx L_{\rm box}$) produces identical $w_p$ and $\Delta\Sigma$ under arbitrary periodic translations.
   - Verify $\xi_2(s) \approx 0$ in real space (zero peculiar velocities) and $\xi_2(s) < 0$ on linear scales with coherent infall velocities.

### Tier 2: Component Integration Tests (`tests/test_integration.py`)
1. **Emulator Training & Accuracy**:
   - Generate a synthetic SHAMe training set on a periodic mock box, train the $w_p$ (2×200) and $\Delta\Sigma$ (3×200) emulators, verify validation error is low, and verify NumPy batch evaluation matches sklearn/backend output to $<10^{-6}$ and evaluates 10,000 samples in $<0.2\,\mathrm{s}$.
2. **Diagnostics Validation (`test_diagnostics.py`)**:
   - Croton+2007 shuffling: verify shuffled catalog has **identical** HOD $\langle N(M_h)\rangle$ and **identical** 1-halo clustering ($r \ll R_{\rm vir}$), while $\xi/\xi_{\rm shuf} > 1$ for $f_k = +1$ and $< 1$ for $f_k = -1$ on large scales!
   - Zheng+2005 HOD fitting: recover known synthetic HOD parameters $(\log M_{\min}, \sigma_{\log M}, \log M_{\rm cut}, \log M_1, \alpha)$ to $<1\%$ error.
   - Cumulative HMF mass alignment: verify aligned catalog reproduces target cumulative HMF identically.

### Tier 3: End-to-End Synthetic Reproduction of `arXiv:2305.09637` (`tests/test_e2e_inference.py`)
1. Generate a synthetic periodic subhalo + DM box, compute $b_1$, choose ground-truth SHAMe parameters with nonzero assembly bias ($\sigma_{\rm lum}=0.8, \log_{10} t_{\rm merger}=-0.2, f_{\rm k,cen+sat}=0.25, f_{\rm k,cen-sat}=0.0, \beta_{\rm lum} t_{\rm dyn}=4.5$), and synthesize noisy mock BOSS-like $w_p(r_p)$ + $\Delta\Sigma(r_\perp)$ observations.
2. Train emulators on LHS parameter samples.
3. Run both **PSO** (mimicking TNG300 validation) and **`emcee` MCMC** (mimicking BOSS inference) with $r_\perp > 0.6\,h^{-1}\mathrm{Mpc}$ scale cut.
4. Verify:
   - Reduced $\chi^2 \sim 1$ and lensing-is-low ratio $A = 1.0 \pm \sigma_A$ consistent with unity.
   - Top 3.7% MCMC posterior envelope brackets the ground-truth $w_p$, $\Delta\Sigma$, and parameters.
   - $f_k = 0$ ablation fit degrades $\chi^2$ / biases $\Delta\Sigma$ relative to free-GAB SHAMe.
   - Post-inference Croton+2007 shuffling recovers positive GAB ($\xi/\xi_{\rm shuf} > 1$) consistent with truth.

### Tier 4: Production Checklist for Real BOSS Reproduction (`arXiv:2305.09637`)
When running with the full BACCO/L-Gadget3 simulations and Amon et al. (2023) BOSS data vectors:
1. Obtain fixed-and-paired gravity-only boxes ($L = 512\,h^{-1}\mathrm{Mpc}$, $N_p = 1536^3$) at $z = 0.240, 0.364, 0.496, 0.592$ for both `PLANCK_2305` and `LOW_S8_2305` cosmologies, including SUBFIND + most-bound-particle orphan catalogs and $1/3000$-diluted DM particles.
2. Precompute $b_1$ on a $256^3$ NGP mesh ($0.008 < k < 0.316\,h\,\mathrm{Mpc}^{-1}$) for each simulation pair.
3. Generate $10{,}000$ LHS SHAMe parameter samples $\times 2$ scatter realizations $\times$ 2 paired boxes per cosmology/sample, measuring $w_p(r_p)$ and $\Delta\Sigma(r_\perp)$ with $\pi_{\max} = 100\,h^{-1}\mathrm{Mpc}$ averaged over 3 LOS axes.
4. Train emulators (90/10 split) and verify $<1\text{--}3\%$ validation accuracy across all fitted bins ($r_\perp > 0.6\,h^{-1}\mathrm{Mpc}$).
5. Load Amon et al. (2023) BOSS LOWZ/CMASS $w_p$ and DES-Y3+KiDS-1000 / HSC-Y1 $\Delta\Sigma$ data vectors and run `emcee` (1,000 walkers × 20,000 steps, 1,000 burn-in) for GC-only, GC+GGL, and $f_k=0$ configurations.
6. Benchmark against `2305.09637` published numbers:
   - LOWZ $z=0.31\text{--}0.43$ joint fit: $\chi^2_{\rm Planck} \approx 3.35$, $\chi^2_{\rm LowS8} \approx 4.06$; $A \approx 1$ across all 4 samples.
   - GAB $\xi/\xi_{\rm shuf} \approx 1.20$ (Planck) and $\approx 1.10$ (Low-$S_8$).
   - Zheng+2005 HOD parameters matching `2305.09637` Table 2 ($\log M_{\min} \approx 13.46$, $\sigma_{\log M} \approx 0.90$ for Planck GC+GGL; $\log M_{\min} \approx 13.15$, $\sigma_{\log M} \approx 0.51$ for Low-$S_8$ GC+GGL).
