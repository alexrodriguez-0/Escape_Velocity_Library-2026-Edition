# Escape Velocity Library — 2026 Edition

Tools to infer **galaxy-cluster masses** $M_{200}$ from the **escape-velocity edge** of the projected radius–velocity phase space. This repository holds the escape-mass pipeline used in **Rodriguez et al. 2026a (in prep.)**. Given the same inputs, it returns the paper's escape masses exactly (see [Validation](#validation)).

The phase-space edge traces the escape speed of the cluster, suppressed because a finite number of galaxies rarely includes one moving at the escape speed. The pipeline measures the edge in radial bins, models it as the escape speed of the halo divided by a calibrated suppression factor $Z_v \ge 1$, and finds the $M_{200}$ whose edge matches.

> **Please cite:** Rodriguez et al. 2026a, in prep.
> For the escape-velocity / weak-lensing concordance analysis, please also cite
> [Rodriguez & Miller (2025), *The Concordance of Weak Lensing and Escape-velocity Mass Estimates for Galaxy Clusters*, ApJ, 995, 213](https://iopscience.iop.org/article/10.3847/1538-4357/ae18ce).

---

## Repository layout

```text
Escape_Velocity_Library-2026-Edition/
├── AGAMA_Zv_calibration/            Z_v calibration for the max edge (66 files, Zv_fits_qH2_<label>.pkl)
├── Example/
│   ├── run_escape_mass_example.ipynb   A7, step by step
│   └── Rines_galaxy_data.txt           HeCS / HeCS-SZ redshifts used in the paper
├── Function_Libraries/
│   ├── escape_mass.py                  the mass estimate of the paper: start here
│   ├── edge_rules.py                   edge rules: the fastest member (the paper) and the bagged maximum
│   ├── escape_analysis_functions.py    phase space, edges, Z_v calibration, likelihood
│   └── escape_theory_functions.py      escape speed, Dehnen/NFW halo, cosmology helpers
└── README.md
```

---

## Quick start

```python
import sys
import numpy as np
sys.path.insert(0, "/path/to/Escape_Velocity_Library-2026-Edition/Function_Libraries")
from escape_mass import escape_mass, plot_phase_space

gal = np.genfromtxt("Example/Rines_galaxy_data.txt")          # columns: RA [deg], Dec [deg], z
cluster = (2.93854167, 32.41569444, 0.106)                     # A7: RA [deg], Dec [deg], z

res = escape_mass(cluster, gal, "AGAMA_Zv_calibration", cosmo_params=[0.3, 0.7], cosmo_name="FlatLambdaCDM")
print(f"log10 M200 = {res['med']:.3f} (+{res['hi'] - res['med']:.3f} / -{res['med'] - res['lo']:.3f})")
plot_phase_space(res, gal)
```

The first call builds a smoothed version of the $Z_v$ calibration (about three minutes) and caches it in `AGAMA_Zv_calibration/zv_cube_cache/`; later calls take seconds to tens of seconds per cluster.

`Example/run_escape_mass_example.ipynb` runs the same cluster and shows the phase space, the edges, the pilot and final posteriors.

---

## The method

### 1. Phase space

Galaxies are placed in projected radius $R$ and line-of-sight velocity

```math
v_{\rm los} = c\,\frac{z_g - z_c}{1 + z_c}.
```

The centre is iterated to the members' biweight location, galaxies beyond `cut` (default 4500 km s$^{-1}$) are removed, and interlopers are removed with the shifting gapper (20 galaxies per bin, 600 km s$^{-1}$ gap) at all radii. A positive `coremin_cut` keeps every galaxy inside `coremin_cut` $\times r_{200}$; the paper uses 0.

### 2. The edge

The edge is measured in 5 radial bins over $0.2$–$1\,r_{200}$. In each bin it is the **fastest member**, the largest $|v_{\rm los}|$, placed at that galaxy's radius. The rule has no free parameter, and the edges are not forced to fall with radius.

The edge statistic and the interloper rejection act on the same fast galaxies, so the paper chooses them together, with the calibration held fixed: among 9 edge rules and 11 gapper settings, the fastest member with the gapper at all radii has the lowest mean squared error of $\log M$ on Millennium halos of known mass (bias $+0.007$ dex, RMSE $0.105$ dex). Smoothing the edges with radius lowers the scatter of the edge profile but not of the mass, and capping them to fall with radius biases the masses low against a calibration made without the cap (paper, Appendix A).

`edge_rule='bag'` gives the bootstrap-aggregated maximum (the expected fastest member of a bootstrap resample of the bin), the rule of the Nov 28, 2026 update, for comparison. It needs a calibration built for it, which is not shipped here.

### 3. The escape speed

The halo is an NFW profile of mass $M_{200}$ with the Duffy et al. (2008) concentration, mapped onto a Dehnen profile fitted in $r/r_{200}$ over $0.2$–$1\,r_{200}$ (the range of the edge data). The escape speed in an accelerating universe is

```math
v_{\rm esc}^2(r) = -2\left[\Psi(r)-\Psi(r_{\rm eq})\right] - q(z)H^2(z)\left(r^2-r_{\rm eq}^2\right),
```

where $q(z)$ is the deceleration parameter and $r_{\rm eq}$ the radius where the gravitational and cosmological accelerations balance. The theory edge in each bin is evaluated at the radius of that bin's edge.

### 4. The suppression $Z_v$

In bin $j$, the measured edge is modelled as $v_{\rm esc}(R_j; M_{200}) / Z_{v,j}$. $Z_v$ depends on how many galaxies sample the bin. It is calibrated **once**, on projections of AGAMA halos, from the fastest bound member of each bin: no interloper rejection and no cap, so the calibration describes sampling alone and does not change when the data-side choices (edge statistic, gapper) do. For each bin, $Z_{v,j}$ follows a skew-$t$ distribution whose skewness and scale are power laws in the bin's member count $N_j$, whose location is an offset power law in $N_j$, and whose tail parameter rises with $N_j$ along a saturating (Hill) curve. $Z_v$ is marginalized in the likelihood with deterministic quadrature nodes. The velocity errors (`vesc_error_floor`, 30 km s$^{-1}$ for HeCS-like redshifts) enter the likelihood as well.

The calibration files `AGAMA_Zv_calibration/Zv_fits_qH2_<label>.pkl` are labelled by $Q = q(z_{\rm cal})E^2(z_{\rm cal})$ of flat ΛCDM at $z_{\rm cal} = 0.01$, from $-1.00$ to $0.48$. A cluster is assigned the label with the same deceleration parameter $q(z)$, and the calibration is smoothed across labels (a robust cubic in each node), so neighbouring labels give continuous $Z_v$.

The calibration belongs to the edge rule: bagged edges sit below the fastest member, so using them with this calibration lowers the masses (by about 0.07 dex in Millennium).

### 5. Free $r_{200}$

The bins scale with $r_{200}$, which depends on the mass being fitted. The pipeline therefore works in two passes (`mode='mix'`):

1. **Pilot.** The posterior of $\log M_{200}$ is computed with the bins moving with each trial mass's $r_{200}$.
2. **Refits.** Every mode of the pilot posterior holding at least 10% of its probability is refitted with the bins fixed at that mode's $r_{200}$. The final posterior is the mixture of these refits, weighted by the modes' probabilities.

No external mass enters. A few clusters have more than one self-consistent $r_{200}$; averaging over the modes keeps such a cluster from jumping between solutions when the data change slightly.

The posterior is evaluated on a grid in $\log_{10} M_{200}$ (step 0.004 dex), and the result reports its median and 16th–84th percentiles. `M200_guess` only sets the grid window ($\pm 1$ dex) and the radius at which the phase space is first checked; it is not a prior on the mass. With `mode='fixed'` and `R200=` (Mpc), the pipeline fits at a fixed $r_{200}$.

---

## Parameters of `escape_mass`

| Parameter | Default | Meaning |
|---|---|---|
| `cluster_positional_data` | | `(ra_deg, dec_deg, z)` of the cluster |
| `galaxy_positional_data` | | `(N, 3)` array: RA [deg], Dec [deg], redshift |
| `path_to_Zv_calibration` | | the `AGAMA_Zv_calibration` directory |
| `cosmo_params`, `cosmo_name` | | e.g. `[Om0, h]`, `'FlatLambdaCDM'` |
| `M200_guess` | 14.8 | log10 $M_{200}$: grid window and first sample check only |
| `coremin_cut` | 0 | radius (in $r_{200}$) inside which the gapper keeps every galaxy; 0 applies it at all radii |
| `cut` | 4500 | $\lvert v_{\rm los}\rvert$ cut [km s$^{-1}$] |
| `bins` | 5 | radial bins over $0.2$–$1\,r_{200}$ |
| `vesc_error_floor` | 30 | velocity error [km s$^{-1}$] |
| `mode` | `'mix'` | `'mix'` (free $r_{200}$) or `'fixed'` (needs `R200`) |
| `edge_rule` | `'max'` | `'max'` (the fastest member; matches the calibration here) or `'bag'` |

In the paper every cluster uses the defaults, except two catalog entries with a smaller `cut`, set by inspecting their phase spaces: A1689 from CCCP (3000 km s$^{-1}$) and A2645 (2500 km s$^{-1}$).

## Outputs

`escape_mass` returns a dictionary:

| Key | Meaning |
|---|---|
| `status` | `'ok'`, or `'invalid'` with a `reason` (e.g. too few galaxies in a bin) |
| `med`, `lo`, `hi` | 50th, 16th, 84th percentiles of $\log_{10}(M_{200}/M_\odot)$ |
| `R200_used` | $r_{200}$ [Mpc] of the refits, weighted by the modes |
| `modes` | the pilot modes: peak, weight, $r_{200}$ and median of each refit |
| `x1`, `l1` / `x2`, `l2` | gridded log posteriors of the pilot and of the final mixture |
| `N_hat`, `y_obs`, `theta` | members per bin, edge speeds [km s$^{-1}$] and edge angles of the dominant mode |
| `pilot_med`, `pilot_lo`, `pilot_hi` | percentiles of the pilot posterior |

`plot_phase_space(res, gal)` draws the members, the interlopers, the edges and the predicted edge (16–84% over $Z_v$) at the median mass.

---

## Diagnostics

Look at the phase space of every cluster. Check that the edges follow the visible envelope of the members and that no bin is set by a few galaxies far from the rest. If an edge is set by a structure along the line of sight, lower `cut`. If the gapper removes members in the core, a positive `coremin_cut` protects it (the paper uses 0 for every cluster). If `res['modes']` has several entries, the cluster has more than one self-consistent $r_{200}$. The mixture accounts for this, but it is worth checking which phase space each mode corresponds to.

---

## Validation

Run with the paper's settings, `escape_mass` reproduces the paper's masses exactly (median and 68% interval identical to every digit). We checked ten catalog entries (A7, A1246, A1689 twice, A1795, A2033, A2219 twice, A2631, ZwCl1021.0+0426), including clusters with two and three pilot modes and one with `cut = 3000`. For A7, with the grid window centred on its lensing mass as in the paper, the result is $\log_{10} M_{200} = 14.856^{+0.101}_{-0.090}$ (14.855 with the default window).

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy scipy astropy matplotlib emcee jupyter
```

`colossus` is needed only for concentration models other than the default Duffy et al. (2008) relation.

---

## Changes from earlier versions

Relative to the 2025 library (Rodriguez & Miller 2025):

1. The edge is still the fastest member in each bin, but the edges are no longer forced to fall with radius.
2. The $Z_v$ calibration is built once from the fastest bound member of AGAMA halos (no gapper, no cap), per radial bin, as a skew-$t$ in each bin's member count, and is marginalized with quadrature nodes.
3. The shifting gapper acts at all radii; the 2025 pipeline did not apply it inside $0.44\,r_{200}$.
4. $Z_v$ is labelled by the deceleration parameter $q(z)$ and smoothed across labels.
5. The NFW halo is mapped onto the Dehnen profile in $r/r_{200}$ over $0.2$–$1\,r_{200}$.
6. The theory edge is evaluated at each bin's edge radius.
7. $r_{200}$ is free and found from the escape data alone: a pilot posterior and a refit at each of its modes, averaged over the modes. Earlier versions used a lensing mass to break ties between modes.
8. The posterior is evaluated on a grid instead of with MCMC.
9. `escape_mass` replaces `MassEstimator_two_stage`, the MCMC driver of the first 2026 release.

Relative to the Nov 28, 2026 update, which used the bootstrap-aggregated maximum with a calibration built for it and kept the gapper out of the inner $0.44\,r_{200}$: the edge is the fastest member, the calibration is the fixed one described above, and the gapper acts at all radii. The edge statistic and the gapper were chosen together by their error in mass on Millennium halos, with the calibration fixed (paper, Appendix A).

The cosmological inference code (fitting $q(z)H^2(z)$ with many clusters) is not part of this repository.

---

## Data acknowledgement

The example data are HeCS and HeCS-SZ redshifts (Rines et al. 2013, 2016). Please cite the original data papers if you use the catalog.

---

## Citation

```text
Rodriguez et al. 2026a, in prep.

Rodriguez, A. & Miller, C. J. 2025, The Concordance of Weak Lensing and Escape-velocity Mass Estimates
for Galaxy Clusters, ApJ, 995, 213. https://iopscience.iop.org/article/10.3847/1538-4357/ae18ce
```
