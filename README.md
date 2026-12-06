# `gab_sham` — Extended Subhalo Abundance Matching (`SHAMe`) & BOSS GC+GGL Inference

A modular, verified Python implementation of the **Subhalo Abundance Matching extended (`SHAMe`)** galaxy-halo connection model and joint **galaxy clustering (GC) + galaxy-galaxy lensing (GGL)** Bayesian inference pipeline from:

- **Contreras, Angulo, Chaves-Montero, White & Aricò (2023)**, *Consistent and simultaneous modelling of galaxy clustering and galaxy-galaxy lensing with Subhalo Abundance Matching*, MNRAS 520, 489 ([arXiv:2211.11745](references/2211.11745.pdf))
- **Contreras, Chaves-Montero & Angulo (2023)**, *Consistent clustering and lensing of SDSS-III BOSS galaxies with an extended abundance matching formalism*, MNRAS 525, 3149 ([arXiv:2305.09637](references/2305.09637.pdf))

---

## 1. Repository Layout

```text
gab_sham/
├── README.md                              # Detailed codebase & workflow documentation (this file)
├── TBD.md                                 # Production data, scaling, BCM & plotting roadmap
├── pyproject.toml                         # Package metadata, dependencies & pytest config
├── docs/
│   └── IMPLEMENTATION_PLAN.md             # Mathematical design & 4-tier testing specification
├── references/
│   ├── 2211.11745.pdf                     # Core paper 1 (TNG300 & L-Galaxies validation)
│   ├── 2305.09637.pdf                     # Core paper 2 (BOSS GC+GGL inference target)
│   └── literature/
│       ├── LITERATURE_REVIEW.md           # Annotated synthesis of all 13 tracked papers
│       ├── references.bib                 # BibTeX entries for core & supporting papers
│       └── *.pdf                          # 11 tracked supporting papers (SHAMe, GAB, BOSS, LF, BCM)
├── src/gab_sham/
│   ├── __init__.py                        # Public package API exports
│   ├── cosmology.py                       # Cosmologies, background functions & BOSS presets
│   ├── bias.py                            # Paranjape+2018 FFT object-by-object linear bias b_1
│   ├── luminosity.py                      # Blanton+2001 Schechter LF & tabulated LF/SMF inversion
│   ├── catalog.py                         # SubhaloCatalog HDF5 I/O & synthetic mock box generator
│   ├── shame.py                           # 5-parameter SHAMe galaxy population engine
│   ├── observables.py                     # w_p, xi_0/2/4, xi_r, DeltaSigma & covariance builders
│   ├── emulator.py                        # LHS design, MLP emulators & pure-NumPy .npz runtime
│   ├── inference.py                       # emcee MCMC, PSO, f_k=0 ablation & lensing ratio A
│   └── diagnostics.py                     # Croton+2007 shuffling GAB, HMF-aligned HOD & Zheng+05 fit
├── scripts/
│   ├── build_training_set.py              # Stage 1 CLI: build LHS SHAMe observable dataset
│   ├── train_emulator.py                  # Stage 2 CLI: train & validate MLP emulators
│   ├── run_boss_inference.py              # Stage 3 CLI: MCMC/PSO inference & lensing ratio A
│   └── run_synthetic_demo.py              # End-to-end self-contained synthetic demonstration
└── tests/
    ├── test_cosmology_and_lf.py           # Cosmology Table 1 & Blanton+2001 quadrature checks
    ├── test_bias.py                       # Exact Paranjape+2018 <b_1> = <P_hm/P_mm> identity
    ├── test_shame.py                      # Orphan/attenuation limits & GAB multiset conservation
    ├── test_observables.py                # Corrfunc vs cKDTree parity & analytic SIS DeltaSigma
    ├── test_diagnostics.py                # Croton+2007 shuffling, Zheng+05 fit & HMF alignment
    └── test_e2e_inference.py              # Full synthetic emulator + PSO + MCMC + A verification
```

---

## 2. Physical Conventions & Units

Following `arXiv:2211.11745` and `arXiv:2305.09637`:
- **Distances / box sizes**: comoving $h^{-1}\mathrm{Mpc}$
- **Velocities & circular velocities ($V_{\rm peak}, V_{\max}, V_{\rm host}$)**: $\mathrm{km\,s}^{-1}$
- **Halo & subhalo masses ($M_{\rm host}, M_{\rm sub}, M_{\rm peak}$)**: $h^{-1}M_\odot$
- **Times ($t_{\rm infall}, t_{\rm d.f.}, t_{\rm dyn}, \beta_{\rm lum} t_{\rm dyn}$)**: $\mathrm{Gyr}$
- **Projected correlation function $w_p(r_p)$**: $h^{-1}\mathrm{Mpc}$
- **Excess surface mass density $\Delta\Sigma(r_\perp)$**: comoving $h\,M_\odot\,\mathrm{pc}^{-2}$
- **Number densities**: $h^3\,\mathrm{Mpc}^{-3}$
- **Logarithms**: base 10 (`log10`) unless explicitly denoted $\ln$.

---

## 3. Module-by-Module Reference (`src/gab_sham/`)

### 3.1 `cosmology.py` — Cosmologies, Background Functions & Sample Presets
Provides flat $w\mathrm{CDM}/\Lambda\mathrm{CDM}$ background quantities and exact parameter presets from Table 1 of `arXiv:2305.09637` and Sec. 2.1 of `arXiv:2211.11745`:
- **`Cosmology`**: Computes $E(z)$, $H(z)$, $S_8 = \sigma_8 \sqrt{\Omega_m / 0.3}$, halo dynamical time $t_{\rm dyn}(z) = 0.1 / H(z)$ [Gyr], redshift-space distortion velocity conversion factor $(1+z)/[100 E(z)]$, and comoving mean matter density $\Omega_m \rho_{\rm crit,0}$ in both $h^2 M_\odot \mathrm{Mpc}^{-3}$ and $(h\,M_\odot\,\mathrm{pc}^{-2})/(h^{-1}\mathrm{Mpc})$.
- **Built-in presets**:
  - `PLANCK_2305` ($\sigma_8=0.810, \Omega_m=0.310, \Omega_b=0.049, h=0.677, n_s=0.967, S_8=0.823$)
  - `LOW_S8_2305` ($\sigma_8=0.754, \Omega_m=0.305, \Omega_b=0.047, h=0.682, n_s=0.965, S_8=0.760$)
  - `TNG300_PLANCK15` ($\sigma_8=0.8159, \Omega_m=0.3089, \Omega_b=0.0486, h=0.6774, n_s=0.9667$)
- **`BOSS_SAMPLES` (`GalaxySampleConfig`)**: Exact redshift bounds, median $z_{\rm eff}$, target number densities, $\pi_{\max} = 100\,h^{-1}\mathrm{Mpc}$, and $r_{\min,\mathrm{GGL}} = 0.6\,h^{-1}\mathrm{Mpc}$ for `LOWZ_L1` ($z_{\rm eff}=0.240, n=3.26\times10^{-4}$), `LOWZ_L2` ($z_{\rm eff}=0.364, n=3.26\times10^{-4}$), `CMASS_C1` ($z_{\rm eff}=0.496, n=3.01\times10^{-4}$), and `CMASS_C2` ($z_{\rm eff}=0.592, n=3.01\times10^{-4}$).
- **`default_boss_rp_bins()`**: Generates the 17 logarithmic bins from $0.05$ to $50\,h^{-1}\mathrm{Mpc}$ from Amon et al. (2023).

### 3.2 `bias.py` — Individual Object-by-Object Linear Bias ($b_1$)
Implements the discrete Fourier estimator of **Paranjape, Hahn & Sheth (2018)** (Eq. 8) as used in **Contreras, Angulo & Zennaro (2021a)** (Eq. 1):
$$b_{1,i} = \frac{\sum_{k \in [k_{\min}, k_{\max}]} N_k \, b_{1,i}(k)}{\sum_{k \in [k_{\min}, k_{\max}]} N_k}, \qquad b_{1,i}(k) = \frac{V_{\rm box}}{P_{\rm mm}(k)} \left\langle e^{i\mathbf{k}\cdot\mathbf{x}_i}\,\delta^*(\mathbf{k})\right\rangle_k$$
- **`compute_bias_field()`**: Assigns dark matter particles onto an $N_g^3$ periodic mesh (`ngp` or `cic`), computes $\delta(\mathbf{k})$ and shell-averaged $P_{\rm mm}(k)$ over $[k_{\min}, k_{\max}]$ (default $[0.008, 0.316]\,h\,\mathrm{Mpc}^{-1}$), and inverse-FFTs the filtered field to obtain $b_1(\mathbf{x})$ in a single $O(N_g^3 \log N_g)$ pass.
- **`compute_individual_bias()`**: Interpolates $b_1(\mathbf{x})$ at object positions using matching `ngp` or `cic` weights, preserving the exact identity $\langle b_1 \rangle_{\mathcal{C}} \equiv \sum_k N_k [P_{\rm hm}(k|\mathcal{C})/P_{\rm mm}(k)] / \sum_k N_k$.

### 3.3 `luminosity.py` — Luminosity & Stellar Mass Functions
- **`SchechterLuminosityFunction` / `BLANTON_2001_R_BAND`**: Implements the Blanton et al. (2001) SDSS $r$-band Schechter function ($\phi_* = 1.46\times10^{-2}\,h^3\mathrm{Mpc}^{-3}, M_* = -20.83, \alpha = -1.20$) used in `arXiv:2305.09637` Sec. 2.1, with monotone `PchipInterpolator` inversion `magnitude_from_number_density(n_cum)` for abundance matching.
- **`TabulatedPropertyFunction`**: Empirical cumulative distribution builder (`from_sample()`) supporting both magnitude (`higher_is_brighter=False`) and stellar mass (`higher_is_brighter=True`, e.g. TNG300 $M_*$ or $M_r$) matching.

### 3.4 `catalog.py` — Subhalo Catalog Container, I/O & Synthetic Generator
- **`SubhaloCatalog`**: Periodic N-body subhalo dataclass storing `pos`, `vel`, `vpeak`, `vmax`, `is_central`, `is_orphan`, `halo_id`, `host_mass`, `host_vel`, `d_host`, `m_sub`, `m_peak`, `t_infall`, `box_size`, `redshift`, `cosmology`, and optional `b1`.
  - `.with_individual_bias(dm_positions, ...)`: Computes Paranjape+2018 $b_1$ (either per subhalo position or inherited from host central).
  - `.save_hdf5()` / `.load_hdf5()`: Lossless HDF5 persistence including cosmology metadata.
- **`generate_synthetic_catalog()`**: Self-contained periodic N-body mock generator producing a log-normal large-scale density field, mass-biased host halos, NFW-distributed resolved and orphan satellites, realistic infall/stripping properties, and clustered DM particles for fast testing and demos.

### 3.5 `shame.py` — Core 5-Parameter `SHAMe` Engine
Implements the exact 5-parameter `SHAMe` prescription (`SHAMeParams`: `sigma_lum`, `log10_t_merger`, `f_k_cen_plus_sat`, `f_k_cen_minus_sat`, `beta_lum_tdyn`, plus optional `f_s`):
1. **Orphan dynamical friction survival (`compute_dynamical_friction_time()`)**: Evaluates the modified Binney & Tremaine (1987) Eq. 7.26 formula (Eq. 1 of `2211.11745` & `2305.09637`) and retains orphans with $t_{\rm infall} \le t_{\rm d.f.}$:
   $$t_{\rm d.f.} = \frac{1.17\,t_{\rm merger}\,d_{\rm host}^2\,V_{\rm host}\,(M_{\rm host}/10^{13}\,h^{-1}M_\odot)^{1/2}}{G\,\ln(M_{\rm host}/M_{\rm sub}+1)\,M_{\rm sub}}$$
2. **Satellite luminosity attenuation**: Excludes satellites with $t_{\rm infall} > \beta_{\rm lum} t_{\rm dyn}$ (plus optional `M_sub < f_s M_peak` tidal disruption from `2012.06596`).
3. **$V_{\rm peak}$ abundance matching + Gaussian scatter**: Maps surviving $V_{\rm peak}$ ranks to the target cumulative luminosity function and adds $\mathcal{N}(0, \sigma_{\rm lum}^2)$ scatter.
4. **Tunable galaxy assembly bias (`apply_assembly_bias_swapping()`)**: Implements the Contreras et al. (2021a) Sec. 4 rank-swapping algorithm separately for centrals ($f_{\rm k,cen} = f_{\rm k,cen+sat} + f_{\rm k,cen-sat}$) and satellites ($f_{\rm k,sat} = f_{\rm k,cen+sat} - f_{\rm k,cen-sat}$) inside narrow $\log_{10} V_{\rm peak}$ bins, strictly preserving the luminosity distribution and satellite fraction.
5. **Fixed number density selection (`SHAMeModel.populate()`)**: Returns a `GalaxyCatalog` containing the brightest $N = \mathrm{round}(n_{\rm target} V_{\rm box})$ galaxies.
- Also defines exact flat prior cubes: `BOSS_2305_BOUNDS` (`2305.09637` Eq. 9) and `tng300_2211_bounds()` (`2211.11745` Eq. 7).

### 3.6 `observables.py` — Clustering, Galaxy-Galaxy Lensing & Covariance
Computes summary statistics using `Corrfunc` when installed with an exact periodic `scipy.spatial.cKDTree` fallback (`backend="auto"|"corrfunc"|"kdtree"`), averaged over all 3 coordinate axes as line-of-sight (`average_los=True`):
- **`compute_wp()`**: Projected correlation function $w_p(r_p) = 2 \int_0^{\pi_{\max}} \xi(r_p, r_\pi)\,dr_\pi$ (with optional RSD along the LOS).
- **`compute_multipoles()`**: Redshift-space multipoles $\xi_\ell(s)$ for $\ell \in \{0, 2, 4\}$ via Legendre integration over $\mu \in [0, 1]$ after applying `apply_rsd()`.
- **`compute_delta_sigma()`**: Galaxy-galaxy lensing excess surface density $\Delta\Sigma(r_\perp) = \overline{\Sigma}(\le r_\perp) - \Sigma(r_\perp)$ [comoving $h\,M_\odot\,\mathrm{pc}^{-2}$], including an exact inner core bin $[10^{-6}, r_{\min}]$ and fine log sub-binning (`n_sub_bins=4`) so uniform backgrounds cancel identically with zero inner truncation bias.
- **`compute_xi_r()`**: Real-space 3D two-point autocorrelation function $\xi(r)$ used in Croton+2007 GAB diagnostics.
- **`compute_covariance_from_samples()`**: Sub-volume sample covariance matrix builder with optional fractional diagonal systematic floor (e.g., 5% in `2211.11745` Sec. 3.2).

### 3.7 `emulator.py` — LHS Training Set & Pure-NumPy MLP Emulators
Reproduces Sec. 3.3 of `2211.11745` and Sec. 3.2 of `2305.09637`:
- **`sample_latin_hypercube()` & `generate_training_set()`**: Samples 5D SHAMe parameter space via Latin Hypercube Sampling (`scipy.stats.qmc.LatinHypercube`), evaluates `SHAMeModel.populate` `n_realizations` times (default 2) per parameter point to suppress scatter noise, computes $w_p$, $\Delta\Sigma$ (and optionally $\xi_0, \xi_2$), and stores a compressed `TrainingSet` `.npz`.
- **`MLPEmulator` & `SHAMeEmulatorSuite`**: Trains separate Adam/ReLU MLPs (`(200, 200)` for $w_p, \xi_0$; `(200, 200, 200)` for $\Delta\Sigma, \xi_2$) on a 90%/10% train/validation split (using log-space targets for strictly positive $w_p, \Delta\Sigma$). Exports weights to `.npz` and executes forward passes purely in vectorized NumPy/BLAS for fast MCMC evaluation.

### 3.8 `inference.py` — `emcee` MCMC, PSO & Lensing-is-Low Consistency
- **`ObservationData` & `SHAMeLikelihood`**: Combines observed summary vectors with either diagonal errors or a full Cholesky-factored covariance matrix, applies per-statistic radial scale cuts (default `r_min_by_stat={"delta_sigma": 0.6}`), and supports fixing parameters (`fixed_params={2: 0.0, 3: 0.0}` for $f_k=0$ ablations).
- **`run_mcmc()` & `MCMCResult`**: Vectorized `emcee.EnsembleSampler` over the prior cube, extracting global best-fit ($\min \chi^2$), 16/50/84th percentiles, and `.top_likelihood_samples(0.037)` (the top $3.7\%$ highest-likelihood samples representing the 5D $1\sigma$ credible volume per `2305.09637` Sec. 3.3).
- **`run_pso()` & `PSOResult`**: Vectorized inertia-weighted Particle Swarm Optimizer (matching `PSOBACCO` usage in `2305.09637` Sec. 3.3 & 4).
- **`compute_lensing_ratio_a()`**: Computes the inverse-variance weighted lensing-is-low amplitude $A$, uncertainty $\sigma_A$, and unweighted mean (Eq. 11 of `2305.09637`).

### 3.9 `diagnostics.py` — Post-Inference Galaxy-Halo Statistics
- **`shuffle_galaxies_croton2007()` & `measure_galaxy_assembly_bias()`**: Implements Croton, Gao & White (2007) halo-mass-binned galaxy shuffling (default $0.1\;\mathrm{dex}$ bins in $\log_{10} M_{\rm host}$, preserving minimum-image intra-halo satellite offsets) and measures $\xi_{\rm orig}(r)/\xi_{\rm shuf}(r)$.
- **`measure_hod()`**: Computes binned $\langle N_{\rm cen}(M_h)\rangle$, $\langle N_{\rm sat}(M_h)\rangle$, and $\langle N_{\rm tot}(M_h)\rangle$.
- **`align_halo_masses_by_hmf()`**: Abundance-matches halo masses to a target cumulative HMF (`2211.11745` Sec. 6.1 & `2305.09637` Fig. 8 right panel).
- **`fit_zheng05_hod()` (`Zheng05HODParams`)**: Fits the 5-parameter Zheng et al. (2005) HOD ($\log M_{\min}, \sigma_{\log M}, \log M_{\rm cut}, \log M_1, \alpha$) as in `2305.09637` Appendix B (Eqs. 14–16, Table 2).
- **`measure_vmax_completeness()`**: Computes galaxy-to-subhalo $V_{\max}$ completeness ratios (`2305.09637` Fig. 2).

---

## 4. Installation & Usage

### Installation
```bash
conda activate cosmo
pip install -e . --no-build-isolation --no-deps
```
*(Or run directly with `PYTHONPATH=src`.)*

### End-to-End Synthetic Demo
Runs all stages (catalog generation, $b_1$, LHS training set, MLP training, PSO + `emcee` MCMC, $f_k=0$ ablation, $A$ ratio, Croton+2007 GAB, and Zheng+2005 HOD fit) in ~40 seconds:
```bash
PYTHONPATH=src python scripts/run_synthetic_demo.py
```

### Production 3-Stage BOSS CLI Pipeline
1. **Build training set** from a `SubhaloCatalog` HDF5 file and DM particle positions (`pos` dataset in HDF5):
   ```bash
   python scripts/build_training_set.py \
     --catalog data/planck_z0364_subhalos.h5 \
     --dm-particles data/planck_z0364_dm.h5 \
     --sample LOWZ_L2 \
     --n-samples 10000 \
     --n-realizations 2 \
     --nthreads 8 \
     --output data/train_planck_lowz_l2.npz
   ```
2. **Train emulators** (`w_p` 2×200 ReLU, `DeltaSigma` 3×200 ReLU):
   ```bash
   python scripts/train_emulator.py \
     --dataset data/train_planck_lowz_l2.npz \
     --output data/emu_planck_lowz_l2.npz
   ```
3. **Run BOSS MCMC inference** (`--obs` `.npz` containing `rp_centers`, `wp`, `wp_err`, `delta_sigma`, `delta_sigma_err`, or `covariance`):
   ```bash
   python scripts/run_boss_inference.py \
     --emulator data/emu_planck_lowz_l2.npz \
     --obs data/boss_lowz_l2_amon2023.npz \
     --mode gc_ggl \
     --r-min-ggl 0.6 \
     --n-walkers 1000 \
     --n-steps 20000 \
     --n-burnin 1000 \
     --run-pso-first \
     --output results/lowz_l2_planck_gc_ggl
   ```
   Pass `--mode gc_only` for clustering-only fits or `--fix-gab-zero` for the $f_k=0$ ablation test (`2305.09637` Fig. 6).

---

## 5. Testing & Verification

Run the complete test suite:
```bash
PYTHONPATH=src pytest
```

All **16 tests** across 6 modules verify:
- [test_cosmology_and_lf.py](tests/test_cosmology_and_lf.py): Exact `2305.09637` Table 1 $S_8$ values, TNG300 $t_{\rm dyn}(0)$, and Blanton+2001 Schechter quadrature + spline round-trip inversion.
- [test_bias.py](tests/test_bias.py): Exact Paranjape+2018 mathematical identity $\langle b_1 \rangle_{\mathcal{C}} = \langle P_{\rm hm}/P_{\rm mm} \rangle$ to $<10^{-11}$ for both NGP and CIC, plus peak vs. void ordering.
- [test_shame.py](tests/test_shame.py): Dynamical friction scalings, exact multiset & satellite-fraction conservation under assembly bias swapping, orphan/`beta_lum` limits, zero-scatter invariance, and HDF5 round-trip I/O.
- [test_observables.py](tests/test_observables.py): Exact `< 1e-10` parity between `Corrfunc` and periodic `cKDTree` for $\xi(r)$, $w_p(r_p)$, $\xi_0(s)$, $\xi_2(s)$, and $\Delta\Sigma(r_\perp)$; analytic Singular Isothermal Sphere (SIS) $\Delta\Sigma(r_\perp)$ verification; periodic translation invariance; and covariance floor behavior.
- [test_diagnostics.py](tests/test_diagnostics.py): Croton+2007 1-halo clustering preservation and positive/negative GAB sign detection, Zheng+2005 5-parameter HOD recovery, HMF mass alignment, and $V_{\max}$ completeness bounds.
- [test_e2e_inference.py](tests/test_e2e_inference.py): Full synthetic emulator training, `.npz` serialization, batched inference speed, PSO + `emcee` MCMC with $r_\perp \ge 0.6\,h^{-1}\mathrm{Mpc}$ masking, top $3.7\%$ credible extraction, and recovery of $A \approx 1$.

---

## 6. Further Reading & Roadmap

- **Annotated Literature Review**: [references/literature/LITERATURE_REVIEW.md](references/literature/LITERATURE_REVIEW.md) & [references/literature/references.bib](references/literature/references.bib)
- **Implementation & Testing Plan**: [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md)
- **Remaining Production Tasks (Data, Adapters, BCM, Plotting)**: [TBD.md](TBD.md)
