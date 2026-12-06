# Literature Review & Reference Map for SHAMe and the Lensing-is-Low Problem

This directory stores the core papers and relevant literature tracking the **Subhalo Abundance Matching extended (SHAMe)** formalism and its application to simultaneous galaxy clustering (GC) and galaxy-galaxy lensing (GGL) inference on SDSS-III BOSS galaxies.

---

## 1. Core Target Papers (`references/`)

| File | Citation | arXiv | Role in Project |
| :--- | :--- | :--- | :--- |
| [2211.11745.pdf](../2211.11745.pdf) | Contreras, Angulo, Chaves-Montero, White & Aricò (2023), MNRAS 520, 489 | `2211.11745` | Validates 5-parameter SHAMe on TNG300 & 5 L-Galaxies SAMs for joint $w_p$, $\xi_0$, $\xi_2$, $\Delta\Sigma$ ($r \in [0.6, 30]\,h^{-1}\mathrm{Mpc}$); demonstrates baryonification down to $0.1\,h^{-1}\mathrm{Mpc}$; validates HOD, group richness lensing, and GAB recovery. |
| [2305.09637.pdf](../2305.09637.pdf) | Contreras, Chaves-Montero & Angulo (2023), MNRAS 525, 3149 | `2305.09637` | **Primary reproduction target.** Applies SHAMe to BOSS-TNG (PSO) and observed BOSS LOWZ/CMASS GC + DES-Y3/KiDS-1000/HSC-Y1 GGL (emulator + `emcee` MCMC) in Planck vs. Low-$S_8$ cosmologies; resolves the lensing-is-low problem ($A \approx 1$) and constrains GAB ($\simeq 20\%$ Planck, $\simeq 10\%$ Low-$S_8$) and Zheng+2005 HODs. |

Extracted LaTeX sources (`.tex`, `.bbl`) are preserved under `references/sources/` for exact equation and parameter verification.

---

## 2. Tracked Supporting Literature (`references/literature/`)

### A. Development of SHAMe & Assembly Bias Modeling

1. **Contreras, Angulo & Zennaro (2021a)** — *A flexible modelling of galaxy assembly bias*, MNRAS 504, 5205 ([2005.03672_Contreras2021a_GAB.pdf](./2005.03672_Contreras2021a_GAB.pdf))
   - Introduces the individual object-by-object large-scale bias $b_1$ (following Paranjape et al. 2018) measured on a $256^3$ NGP grid over $0.008 < k/(h\,\mathrm{Mpc}^{-1}) < 0.316$.
   - Defines the exact rank-swapping algorithm (`f_k` parameter in $[-1, 1]$) performed separately for centrals (`f_{k,cen}`) and satellites (`f_{k,sat}`) inside narrow $V_{\rm peak}$ bins, strictly conserving the luminosity/stellar mass distribution and satellite fraction.
   - Demonstrates recovery of two-point and three-point (bispectrum) galaxy assembly bias in TNG300 and SAGE.

2. **Contreras, Angulo & Zennaro (2021c)** — *A flexible subhalo abundance matching model for galaxy clustering in redshift space*, MNRAS 508, 175 ([2012.06596_Contreras2021c_SHAMe.pdf](./2012.06596_Contreras2021c_SHAMe.pdf))
   - Establishes the full SHAMe architecture on low-resolution dark-matter-only simulations (`TNG300-mimic`, $625^3$ particles, $64\times$ lower mass resolution than TNG300).
   - Introduces the modified Binney & Tremaine (1987) Eq. 7.26 dynamical friction merger timescale $t_{\rm d.f.}$ with free parameter $t_{\rm merger}$ and host-mass factor $(M_{\rm host}/10^{13}\,h^{-1}M_\odot)^{1/2}$ for orphan galaxies.
   - Introduces satellite tidal disruption ($M_{\rm sub} < f_s M_{\rm peak}$, later superseded for optical luminosity samples by $t_{\rm infall} > \beta_{\rm lum} t_{\rm dyn}$ in `2211.11745` and `2305.09637`).

3. **Contreras et al. (2023)** — *The MillenniumTNG Project: Inferring cosmology from galaxy clustering with SHAMe*, MNRAS 524, 2489 ([2210.10075_Contreras2023_MTNG_SHAMe.pdf](./2210.10075_Contreras2023_MTNG_SHAMe.pdf))
   - Introduces the $M_r$-selected luminosity attenuation prescription $t_{\rm infall} > \beta_{\rm lum} t_{\rm dyn}$ ($t_{\rm dyn} = 0.1/H(z)$).
   - Combines SHAMe with Angulo & White (2010) / Contreras et al. (2020) cosmology rescaling for cosmological inference from redshift-space clustering.

4. **Chaves-Montero et al. (2016)** — *Subhalo abundance matching and assembly bias in the EAGLE simulation*, MNRAS 460, 3100 ([1507.01948_ChavesMontero2016_EAGLE_SHAM.pdf](./1507.01948_ChavesMontero2016_EAGLE_SHAM.pdf))
   - Demonstrates why $V_{\rm peak}$ (and relaxed/infall velocity proxies) outperforms $M_{\rm peak}$ for SHAM, and quantifies the assembly bias deficit of standard SHAM relative to hydrodynamical simulations.

### B. Halo-by-Halo Bias & Shuffling Estimators

5. **Paranjape, Hahn & Sheth (2018)** — *Halo assembly bias and the tidal anisotropy of the local halo environment*, MNRAS 476, 3631 ([1706.09906_Paranjape2018_IndividualBias.pdf](./1706.09906_Paranjape2018_IndividualBias.pdf))
   - Derives the exact discrete-Fourier object-by-object linear bias estimator $b_{1,h} = \sum_{\text{low }k} N_k b_{1,h}(k) / \sum_{\text{low }k} N_k$, proving that its average over any selection $\mathcal{C}$ equals the traditional cross-power ratio $P_{\rm hm}(k)/P_{\rm mm}(k)$.

6. **Croton, Gao & White (2007)** — *Halo assembly bias and its effects on galaxy clustering*, MNRAS 374, 1303 ([0605402_Croton2007_Shuffling.pdf](./0605402_Croton2007_Shuffling.pdf))
   - Defines the halo-mass-binned galaxy shuffling method (0.1 dex bins in $\log_{10} M_{\rm host}$, preserving intra-halo satellite offsets) to measure galaxy assembly bias via $\xi(r)/\xi_{\rm shuffle}(r) = b_{\rm GAB}^2$.

### C. Lensing-is-Low Problem & BOSS Observational Data

7. **Leauthaud et al. (2017)** — *Lensing is low: cosmology, galaxy formation, or new physics?*, MNRAS 467, 3024 ([1611.08606_Leauthaud2017_LensingIsLow.pdf](./1611.08606_Leauthaud2017_LensingIsLow.pdf))
   - First detection of the 20–40% lensing-is-low discrepancy between BOSS CMASS clustering-calibrated HOD/SHAM models and CFHTLenS/CS82 galaxy-galaxy lensing.

8. **Amon et al. (2023)** — *Consistent lensing and clustering in a low-$S_8$ Universe with BOSS, DES Year 3, HSC Year 1 and KiDS-1000*, MNRAS 518, 477 ([2202.07440_Amon2023_BOSS_Lensing.pdf](./2202.07440_Amon2023_BOSS_Lensing.pdf))
   - Source of the BOSS LOWZ (L1: $z \in [0.15, 0.31]$, median $0.240$; L2: $z \in [0.31, 0.43]$, median $0.364$) and CMASS (C1: $z \in [0.43, 0.54]$, median $0.496$; C2: $z \in [0.54, 0.70]$, median $0.592$) $w_p(r_p)$ ($\pi_{\max} = 100\,h^{-1}\mathrm{Mpc}$, 17 log bins in $[0.05, 50]\,h^{-1}\mathrm{Mpc}$) and DES-Y3 + KiDS-1000 / HSC-Y1 $\Delta\Sigma(r_\perp)$ measurements fitted in `2305.09637`.
   - Defines the Planck ($S_8 \approx 0.82\text{--}0.83$) vs. Lensing/Low-$S_8$ ($S_8 = 0.76$) cosmological comparison framework.

9. **Chaves-Montero, Angulo & Contreras (2023)** — *The galaxy formation origin of the lensing is low problem*, MNRAS 521, 937 ([2211.01744_ChavesMontero2023_LensingIsLow.pdf](./2211.01744_ChavesMontero2023_LensingIsLow.pdf))
   - Constructs the colour-selected `BOSS-TNG` sample in TNG300 and proves that standard HODs suffer the same lensing-is-low discrepancy due to ignoring galaxy assembly bias, satellite spatial segregation, non-standard central incompleteness, and baryonic feedback.
   - Defines the inverse-variance weighted lensing-is-low amplitude metric $A$ (Eq. 11 of `2305.09637`).

### D. Luminosity Function & Baryonification

10. **Blanton et al. (2001)** — *The Luminosity Function of Galaxies in SDSS Commissioning Data*, AJ 121, 2358 ([0012085_Blanton2001_SDSS_LF.pdf](./0012085_Blanton2001_SDSS_LF.pdf))
    - Provides the $r$-band Schechter luminosity function used in `2305.09637` to assign physical magnitude units to $\sigma_{\rm lum}$:
      $$\phi_* = 1.46 \times 10^{-2}\,h^3\,\mathrm{Mpc}^{-3}, \quad M_* = -20.83, \quad \alpha = -1.20$$

11. **Aricò et al. (2021b)** — *Simultaneous modelling of matter power spectrum and bispectrum in the presence of baryons*, MNRAS 506, 4070 ([2009.14225_Arico2021b_Baryonification.pdf](./2009.14225_Arico2021b_Baryonification.pdf))
    - Describes the 7-parameter baryonification model used in `2211.11745` (Sec. 5) and validated in `2305.09637` (Sec. 5) to establish that baryonic effects are negligible for $\Delta\Sigma(r_\perp)$ at $r_\perp > 0.6\,h^{-1}\mathrm{Mpc}$ (TNG300) and $\gtrsim 1\,h^{-1}\mathrm{Mpc}$ (BAHAMAS).

---

## 3. Summary of Key Numerical Constants & Configurations Across Core Papers

| Quantity | `2211.11745` (TNG300 $M_r$) | `2305.09637` (BOSS LOWZ/CMASS) |
| :--- | :--- | :--- |
| Primary subhalo proxy | $V_{\rm peak}$ | $V_{\rm peak}$ |
| Target LF | TNG300 $r$-band LF | Blanton et al. (2001) SDSS $r$-band Schechter |
| $\sigma_{\rm lum}$ prior | $[0, 0.3]$ | $[0, 2.0]$ mag |
| $\log_{10}(t_{\rm merger})$ prior | $[-1.5, 1.2]$ | $[-1.5, 1.2]$ |
| $f_{\rm k,cen+sat}$ prior | $[-0.5, 0.5]$ | $[-0.5, 0.5]$ |
| $f_{\rm k,cen-sat}$ prior | $[-0.5, 0.5]$ | $[-0.5, 0.5]$ |
| Attenuation parameter prior | $\beta_{\rm lum} \in [2.5, 10.5]$ | $\beta_{\rm lum} t_{\rm dyn} \in [0, 9]\,\mathrm{Gyr}$ |
| $w_p$ / $\Delta\Sigma$ $\pi_{\max}$ | $30\,h^{-1}\mathrm{Mpc}$ | $100\,h^{-1}\mathrm{Mpc}$ (BOSS), $30\,h^{-1}\mathrm{Mpc}$ (TNG300) |
| GGL $r_{\min}$ cut | $0.6\,h^{-1}\mathrm{Mpc}$ ($0.1$ w/ BCM) | $0.6\,h^{-1}\mathrm{Mpc}$ |
| Target $n_{\rm gal}$ ($h^3\mathrm{Mpc}^{-3}$) | $10^{-2},\; 3.16\times 10^{-3},\; 8.7\times 10^{-4}$ | LOWZ: $3.26\times 10^{-4}$, CMASS: $3.01\times 10^{-4}$ |
| Cosmologies | Planck15 ($\Omega_m=0.3089, \sigma_8=0.8159$) | Planck ($\sigma_8=0.810, \Omega_m=0.310, S_8=0.823$); Low-$S_8$ ($\sigma_8=0.754, \Omega_m=0.305, S_8=0.760$) |
| Emulator architecture | $w_p,\xi_0$: 2×200 ReLU; $\xi_2,\Delta\Sigma$: 3×200 ReLU | $w_p$: 2×200 ReLU; $\Delta\Sigma$: 3×200 ReLU |
| Posterior sampler | `emcee` (1000×10k, 1k burn-in) | `emcee` (1000×20k, 1k burn-in) + PSO (`PSOBACCO`) for TNG300 |
| $1\sigma$ mock envelope | Random posterior draws (100–200) | Top $3.7\%$ highest-likelihood MCMC samples (5D $1\sigma$ volume) |
