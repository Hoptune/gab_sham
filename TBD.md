# TBD: Roadmap to Full Production Reproduction of `arXiv:2305.09637`

The core `gab_sham` library, CLI pipeline, and 16-test verification suite (`tests/`) are implemented and verified on synthetic periodic catalogs. This document tracks all remaining items required to move from the verified synthetic workflow to full production reproduction of the published SDSS-III BOSS results in Contreras, Chaves-Montero & Angulo (2023, `arXiv:2305.09637`).

---

## 1. External Data & Simulation Inputs

- **Gravity-only N-body simulation catalogs (`Planck` & `Low S8` cosmologies)**
  - Fixed-and-paired boxes (Angulo & Pontzen 2016) of volume $(512\,h^{-1}\mathrm{Mpc})^3$ with $1536^3$ particles at the four BOSS median redshifts ($z = 0.240, 0.364, 0.496, 0.592$), matching `PLANCK_2305` and `LOW_S8_2305` in [cosmology.py](src/gab_sham/cosmology.py).
  - Subhalo + most-bound-particle orphan catalogs providing `pos`, `vel`, `vpeak`, `vmax`, `is_central`, `is_orphan`, `halo_id`, `host_mass`, `host_vel`, `d_host`, `m_sub`, `m_peak`, and `t_infall`.
  - Dark matter particle catalogs diluted by $\sim 1/3000$ for sub-percent $\Delta\Sigma(r_\perp)$ and Paranjape+2018 $b_1$ estimation.
- **TNG300 / `TNG300-mimic` validation catalogs (`arXiv:2305.09637` Sec. 4)**
  - `TNG300-mimic` ($205\,h^{-1}\mathrm{Mpc}$, $625^3$ particles) + `BOSS-TNG` color-selected target observables ($w_p$, $\xi_0$, $\xi_2$, $\Delta\Sigma$) and 64-subvolume BACCO covariance matrix (`arXiv:2211.11745` Sec. 3.2) for verifying zero lensing-is-low bias in the `BOSS-TNG` test case.
- **BOSS + Weak Lensing Observational Data (`Amon et al. 2023`, `arXiv:2202.07440`)**
  - Package BOSS `LOWZ_L1` ($z=0.15\text{--}0.31$), `LOWZ_L2` ($z=0.31\text{--}0.43$), `CMASS_C1` ($z=0.43\text{--}0.54$), and `CMASS_C2` ($z=0.54\text{--}0.70$) $w_p(r_p)$ ($\pi_{\max}=100\,h^{-1}\mathrm{Mpc}$) and DES-Y3 + KiDS-1000 / HSC-Y1 $\Delta\Sigma(r_\perp)$ measurements and $1\sigma$ uncertainties into the `.npz` schema expected by [scripts/run_boss_inference.py](scripts/run_boss_inference.py) (`rp_centers`, `wp`, `wp_err`, `delta_sigma`, `delta_sigma_err`, optional `covariance`).

---

## 2. Simulation & Data Format Adapters

- **Halo-finder / simulation catalog adapters**: Add converters into `SubhaloCatalog` HDF5 format (`src/gab_sham/catalog.py`) for:
  - `L-Gadget3` / `SUBFIND` + most-bound-particle orphan tracker (BACCO / MillenniumXXL format).
  - `Rockstar` + `ConsistentTrees` merger trees (reconstructing `vpeak`, `t_infall`, and orphan tracks).
  - IllustrisTNG HDF5 group/subhalo catalogs + SubLink merger trees (for `TNG300` / `BOSS-TNG` reference benchmarks).
  - `AbacusSummit` CompaSO halo/subhalo catalogs.
- **Fixed-and-paired two-box averaging wrapper**: Extend [scripts/build_training_set.py](scripts/build_training_set.py) to accept pairs of opposite-phase simulation catalogs (`phase_A`, `phase_B`) and average $w_p$, $\Delta\Sigma$, $\xi_0$, and $\xi_2$ across both boxes per parameter point (Angulo & Pontzen 2016).

---

## 3. Compute & Scaling Enhancements

- **MPI / `multiprocessing` parallelization for training set generation**: Parallelize `generate_training_set` in [src/gab_sham/emulator.py](src/gab_sham/emulator.py) and [scripts/build_training_set.py](scripts/build_training_set.py) across ranks/workers so generating $10{,}000 \times 2$ mocks on $(512\,h^{-1}\mathrm{Mpc})^3$ boxes scales across multi-core nodes.
- **Optional GPU training backend for `MLPEmulator`**: Add an optional PyTorch or TensorFlow/Keras training backend in [src/gab_sham/emulator.py](src/gab_sham/emulator.py) for rapid training on $10{,}000\text{--}121{,}000$ mocks while exporting weights to the existing pure-NumPy `.npz` inference format.

---

## 4. Extended Physics & Analysis Modules

- **Baryonification (BCM) hook (`arXiv:2211.11745` Sec. 5)**: Add an interface to apply the 7-parameter baryonification displacement field (Aricò et al. 2021b) to dark matter particle positions, enabling $\Delta\Sigma(r_\perp)$ modeling down to $r_\perp = 0.1\,h^{-1}\mathrm{Mpc}$ (instead of masking $r_\perp < 0.6\,h^{-1}\mathrm{Mpc}$).
- **Post-inference MCMC-to-simulation driver**: Create a script that draws 100–200 parameter vectors from the top $3.7\%$ highest-likelihood MCMC samples, directly populates the target simulation with `SHAMeModel.populate`, and aggregates posterior mean and $1\sigma$ uncertainty bands for:
  - Croton et al. (2007) galaxy assembly bias $\xi(r)/\xi_{\rm shuf}(r)$ (`arXiv:2305.09637` Fig. 7).
  - HMF-aligned HODs and Zheng et al. (2005) 5-parameter HOD fits (`arXiv:2305.09637` Fig. 8 & Table 2).
- **Cosmology-rescaling interface**: Integrate Angulo & White (2010) / Contreras et al. (2020) N-body cosmology rescaling to support joint cosmological + SHAMe parameter inference (`arXiv:2210.10075`).

---

## 5. Publication Figures & Quantitative Benchmarks

- **Plotting scripts reproducing `arXiv:2305.09637` figures**:
  - Fig. 1 & Fig. 2: `BOSS-TNG` $w_p, \xi_0, \xi_2, \Delta\Sigma$ fits and $V_{\max}$ completeness comparison.
  - Fig. 3 & Fig. A1: BOSS `LOWZ_L2` (and `L1`, `C1`, `C2`) $w_p$ and $\Delta\Sigma$ fits + normalized residuals for `Planck` vs. `Low S8` with $1\sigma$ (`top 3.7%`) shaded bands.
  - Fig. 4: Scale-dependent $\Delta\Sigma_{\rm BOSS}/\Delta\Sigma_{\rm SHAMe}$ ratio and summary lensing-is-low amplitude $A$ across all 4 BOSS samples.
  - Fig. 5: Marginalized 1- and 2-$\sigma$ 5D parameter corner plots comparing `Planck` vs. `Low S8`.
  - Fig. 6: Free-GAB vs. fixed-$f_k=0$ ablation comparison demonstrating the $\sim 25\%$ small-scale GGL overprediction when assembly bias is suppressed.
  - Fig. 7 & Fig. 8: Posterior galaxy assembly bias ($\xi/\xi_{\rm shuf}$) and HMF-aligned HODs for GC-only vs. GC+GGL.
- **Target benchmark checks once BOSS + N-body inputs are wired in**:
  - `LOWZ_L2` joint GC+GGL $\chi^2_{\rm Planck} \approx 3.35$ and $\chi^2_{\rm Low\,S8} \approx 4.06$, with $A \approx 1$ within $1\sigma$ across samples.
  - Large-scale GAB $\xi/\xi_{\rm shuf} \approx 1.20$ (`Planck`) and $\approx 1.10$ (`Low S8`).
  - Zheng+2005 HOD parameters matching `arXiv:2305.09637` Table 2.
