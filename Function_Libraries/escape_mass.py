"""Escape-velocity mass of a galaxy cluster, as in Rodriguez et al. (2026).

    from escape_mass import escape_mass, plot_phase_space
    res = escape_mass(cluster_positional_data, galaxy_positional_data, path_to_Zv_calibration, cosmo_params)
    print(res['med'], res['lo'], res['hi'])          # log10 M200 [Msun]: median and 68% interval
    plot_phase_space(res)

Method (each step is the paper's choice; see the README):
  * Phase space: projected radius and v_los = c (z_g - z_c)/(1 + z_c), recentred, |v_los| < cut, interlopers removed
    with the shifting gapper (20 galaxies per bin, 600 km/s) at all radii (coremin_cut = 0).
  * Edge: in each of 5 radial bins over 0.2-1 r200, the fastest member of the bin (largest |v_los|), at its radius.
  * Theory: the escape speed of a Dehnen profile fitted to an NFW halo of mass M200 (Duffy et al. 2008 concentration),
    fitted in r/r200 over 0.2-1 r200, with the cosmological q(z) H(z)^2 term.
  * Sampling: the observed edge in bin j is v_esc / Z_v,j with Z_v,j >= 1. Z_v is calibrated once, on the fastest
    bound member of projected AGAMA halos (no interloper rejection, no cap), as a function of the bin's member count
    and q(z), and marginalized with quadrature nodes.
  * Free r200: the bins move with each trial mass in a first pass (pilot). Every mode of the pilot holding at least
    10% of its probability is refitted with the bins fixed at that mode's r200, and the mass posterior is the mixture
    of these refits weighted by the modes' probabilities (mode='mix'). No external mass enters.

The posterior is evaluated on a grid of log10 M200 (step 0.004 dex). M200_guess only sets the grid window
(M200_guess +- 1 dex) and the radius used to check that the phase space is usable; it is not a prior on the mass.
"""
import functools
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
import astropy.units as u

import escape_theory_functions as ETF
import escape_analysis_functions as EAF
import edge_rules

STEP = 0.004                   # grid step in log10 M200 [dex]
_MODELERS = {}


def configure(edge_rule='max', x_min=0.2, edge_range=(0.2, 1.0)):
    """Set the module-level choices of the paper: edge rule, Dehnen fit range, Z_v lookup by q(z) on the smoothed
    calibration, and the radial range of the edge bins (in units of r200)."""
    edge_rules.patch_get_edge(edge_rule)
    EAF.dehnen_nfwM200_errors = functools.partial(ETF.dehnen_nfwM200_errors, x_min=x_min)
    EAF.MASS_ZV_VARIABLE = 'q'
    EAF.MASS_ZV_INTERP = 'smooth'
    EAF.EDGE_RANGE = tuple(edge_range)


def modeler(path_to_Zv_calibration):
    """One EscapeVelocityModeling per calibration directory (it caches the calibration files)."""
    key = str(path_to_Zv_calibration)
    if key not in _MODELERS:
        _MODELERS[key] = EAF.EscapeVelocityModeling(path_to_calibration=key)
    return _MODELERS[key]


def _r200_of(logM, z, cosmo_params, cosmo_name):
    rho_c = EAF.rho_crit_z(z, cosmo_params, cosmo_name).to(u.Msun / u.Mpc ** 3).value
    return (3.0 * 10 ** logM / (200.0 * 4.0 * np.pi * rho_c)) ** (1 / 3)


def preflight(cpd, gal, logM, coremin_cut, cut, bins, cosmo_params, cosmo_name, NON_INC=False):
    """r200 of the first mass near logM (offsets up to +-0.3 dex) whose phase space passes the sample checks.
    Returns (R200, offset, None) or (None, None, reason)."""
    why = None
    for d in [0.0, -0.05, 0.05, -0.1, 0.1, -0.15, 0.15, -0.2, 0.2, -0.3, 0.3]:
        R = _r200_of(logM + d, cpd[2], cosmo_params, cosmo_name)
        try:
            EAF.preflight_validate_or_raise(cpd, gal, R, coremin_cut, cut, bins, cosmo_params, cosmo_name, False,
                                            NON_INC=NON_INC, smooth=False)
            return R, d, None
        except EAF.InvalidSampleError as e:
            why = str(e)
    return None, None, why


def grid_lnp(est, lo, hi):
    """log posterior of an estimator on the log10 M200 grid over [lo, hi)."""
    x = np.arange(lo + STEP / 2, hi, STEP)
    return x, np.array([est.lnprob(np.array([v])) for v in x], float)


def quant(x, lp, qs):
    """Quantiles of a gridded log posterior."""
    p = np.exp(lp - np.nanmax(lp))
    p[~np.isfinite(p)] = 0
    c = np.cumsum(p)
    c /= c[-1]
    return np.interp(qs, c, x)


def basins(x, lp, min_frac=0.10):
    """Modes of a gridded posterior as [(peak, weight)]: the lightly smoothed posterior is split at the minima between
    its peaks; modes below min_frac of the probability are dropped and the weights renormalized."""
    p = np.exp(lp - np.nanmax(lp))
    p[~np.isfinite(p)] = 0
    m = np.sum(x * p) / p.sum()
    sd = np.sqrt(np.sum((x - m) ** 2 * p) / p.sum())
    ps = gaussian_filter1d(p, max(0.12 * sd / STEP, 0.5))
    pk, _ = find_peaks(np.r_[0, ps, 0], prominence=0.005 * ps.max())
    pk = pk - 1
    if len(pk) <= 1:
        return [(float(x[np.argmax(ps)]), 1.0)]
    tr = [a + np.argmin(ps[a:b + 1]) for a, b in zip(pk[:-1], pk[1:])]
    bnd = np.r_[0, tr, len(x)]
    c = [(float(x[pk[k]]), float(p[bnd[k]:bnd[k + 1]].sum() / p.sum())) for k in range(len(pk))]
    keep = [t for t in c if t[1] >= min_frac] or [max(c, key=lambda t: t[1])]
    s = sum(t[1] for t in keep)
    return [(a, b / s) for a, b in keep]


def escape_mass(cluster_positional_data, galaxy_positional_data, path_to_Zv_calibration, cosmo_params,
                cosmo_name='FlatLambdaCDM', M200_guess=14.8, coremin_cut=0.0, cut=4500.0, bins=5,
                vesc_error_floor=30.0, mode='mix', R200=None, edge_rule='max', min_mode_fraction=0.10):
    """Escape-velocity M200 of one cluster.

    Parameters
    ----------
    cluster_positional_data : (ra_deg, dec_deg, z) of the cluster.
    galaxy_positional_data : (N, 3) array of (ra_deg, dec_deg, z) of the galaxies around it.
    path_to_Zv_calibration : directory of the Zv_fits_qH2_*.pkl files (AGAMA_Zv_calibration/ in this repository).
    cosmo_params, cosmo_name : e.g. [Om0, h] and 'FlatLambdaCDM'.
    M200_guess : log10 M200 [Msun]; sets the grid window (+-1 dex) and the radius of the sample checks only.
    coremin_cut : radius (in r200) inside which the shifting gapper keeps every galaxy. 0 (the paper) applies the
        gapper at all radii.
    cut : |v_los| cut [km/s] of the phase space.
    bins : number of radial bins over 0.2-1 r200.
    vesc_error_floor : velocity error [km/s] added to each edge (30 km/s for HeCS-like redshifts).
    mode : 'mix' (free r200, the paper) or 'fixed' (bins fixed at R200 [Mpc], which must then be given).
    edge_rule : 'max' (the paper: the fastest member; matches the calibration shipped here) or 'bag' (the
        bootstrap-aggregated maximum, which needs a calibration built for it; not shipped).

    Returns
    -------
    dict with status ('ok' or 'invalid'), med, lo, hi (16/50/84% of log10 M200), R200_used (mixture-weighted r200
    [Mpc]), modes (the pilot modes and their refits), the gridded posteriors (x1, l1 pilot; x2, l2 final) and, for the
    dominant mode, the edge data (N_hat per bin, edge speeds y_obs, edge angles theta), plus the inputs needed by
    plot_phase_space.
    """
    configure(edge_rule)
    mod = modeler(path_to_Zv_calibration)
    cpd = tuple(float(v) for v in cluster_positional_data)
    gal = np.asarray(galaxy_positional_data, float)
    lo, hi = M200_guess - 1.0, M200_guess + 1.0
    base = dict(cluster_positional_data=cpd, cosmo_params=list(cosmo_params), cosmo_name=cosmo_name,
                coremin_cut=coremin_cut, cut=cut, bins=bins, vesc_error_floor=vesc_error_floor, mode=mode,
                edge_rule=edge_rule, path_to_Zv_calibration=str(path_to_Zv_calibration))
    args = (cosmo_params, cosmo_name, False, vesc_error_floor)

    def estimator(R, a, b, fix):
        return EAF.MCMCMassEstimator(mod, cpd, gal, coremin_cut, cut, bins, R, a, b, *args,
                                     fix_R200=fix, NON_INC=False, smooth=False)

    def edge_data(e):
        return dict(N_hat=np.asarray(e._cache['N_hat'], float).copy(),
                    theta=np.asarray(e._cache['vesc_data_theta'], float).ravel().copy(),
                    y_obs=np.asarray(e._cache['y_obs'], float).copy())

    if mode == 'fixed':
        if R200 is None:
            raise ValueError("mode='fixed' needs R200 [Mpc]")
        e = estimator(R200, lo, hi, True)
        x, l = grid_lnp(e, lo, hi)
        if not np.isfinite(l).any():
            return dict(base, status='invalid', reason='-inf everywhere')
        q16, q50, q84 = quant(x, l, [0.158655, 0.5, 0.841345])
        return dict(base, status='ok', med=float(q50), lo=float(q16), hi=float(q84), R200_used=float(R200),
                    x2=x, l2=l, **edge_data(e))
    if mode != 'mix':
        raise ValueError("mode must be 'mix' or 'fixed'")

    R0, _, why = preflight(cpd, gal, M200_guess, coremin_cut, cut, bins, cosmo_params, cosmo_name)
    if R0 is None:
        return dict(base, status='invalid', reason=why)
    # pilot: bins follow each trial mass's r200
    e1 = estimator(R0, lo, hi, False)
    x1, l1 = grid_lnp(e1, lo, hi)
    if not np.isfinite(l1).any():
        return dict(base, status='invalid', reason='pilot -inf everywhere')
    B = basins(x1, l1, min_mode_fraction)
    glo, ghi = min(lo, min(p for p, _ in B) - 1), max(hi, max(p for p, _ in B) + 1)
    xg = np.arange(glo + STEP / 2, ghi, STEP)
    pm, modes, top = np.zeros(len(xg)), [], {}
    # refit every mode with the bins fixed at its r200; mix the refits with the modes' weights
    for pk, w in B:
        R1, _, why = preflight(cpd, gal, pk, coremin_cut, cut, bins, cosmo_params, cosmo_name)
        if R1 is None:
            modes.append(dict(peak=pk, w=w, status='invalid', reason=str(why)))
            continue
        e2 = estimator(R1, glo, ghi, True)
        l2 = np.array([e2.lnprob(np.array([v])) for v in xg], float)
        if not np.isfinite(l2).any():
            modes.append(dict(peak=pk, w=w, status='invalid', reason='-inf everywhere'))
            continue
        q = np.exp(l2 - np.nanmax(l2))
        q[~np.isfinite(q)] = 0
        q /= q.sum()
        pm += w * q
        modes.append(dict(peak=pk, w=w, R200=float(R1), med=float(np.interp(0.5, np.cumsum(q), xg)), status='ok'))
        if w >= max(c['w'] for c in modes):
            top = dict(edge_data(e2), R200_top=float(R1))
    ok = [c for c in modes if c['status'] == 'ok']
    if pm.sum() <= 0:
        return dict(base, status='invalid', reason='no usable mode', modes=modes)
    with np.errstate(divide='ignore'):
        lm = np.log(pm / pm.sum())
    q16, q50, q84 = quant(xg, lm, [0.158655, 0.5, 0.841345])
    p16, p50, p84 = quant(x1, l1, [0.158655, 0.5, 0.841345])
    return dict(base, status='ok', med=float(q50), lo=float(q16), hi=float(q84),
                pilot_med=float(p50), pilot_lo=float(p16), pilot_hi=float(p84), modes=modes, nmodes=len(B),
                R200_used=float(sum(c['w'] * c['R200'] for c in ok) / sum(c['w'] for c in ok)),
                x1=x1, l1=l1, x2=xg, l2=lm, **top)


def _wquant(vals, w, qs):
    o = np.argsort(vals)
    cw = np.cumsum(w[o])
    cw /= cw[-1]
    return np.interp(qs, cw, vals[o])


def phase_space(res, galaxy_positional_data, R200=None, logM=None):
    """Members, interlopers, edges and the predicted edge (16/50/84% over Z_v) at mass logM (default: the median)
    for the phase space at R200 (default: the dominant mode's r200)."""
    configure(res['edge_rule'])
    mod = modeler(res['path_to_Zv_calibration'])
    cpd, cp, cn = res['cluster_positional_data'], res['cosmo_params'], res['cosmo_name']
    R2 = R200 or res.get('R200_top') or res['R200_used']
    lm = res['med'] if logM is None else logM
    bins = res['bins']
    out = EAF.mass_estimation_preprocessing(cpd, galaxy_positional_data, R2, R2, res['coremin_cut'], res['cut'], bins,
                                            cp, cn, False, False, False, validate_N=False)
    gr, gv, Nh, er, eth, ev = out[:6]
    est = EAF.MCMCMassEstimator(mod, cpd, galaxy_positional_data, res['coremin_cut'], res['cut'], bins, R2, lm - 1,
                                lm + 1, cp, cn, False, res['vesc_error_floor'], fix_R200=True, NON_INC=False,
                                smooth=False)
    Z, lW = est._zv_nodes(np.asarray(Nh, float))
    lW = np.broadcast_to(lW if np.ndim(lW) == 2 else np.asarray(lW)[:, None], Z.shape)
    _, yth = mod.v_esc_den_M200(eth, np.array([cpd[2]]), np.array([10 ** lm]), cp, cn)
    yth = np.asarray(yth, float).ravel()
    pred = np.array([_wquant(yth[b] / Z[:, b], np.exp(lW[:, b]), (0.16, 0.5, 0.84)) for b in range(bins)])
    return dict(R200=R2, logM=lm, r=np.asarray(gr, float), v=np.asarray(gv, float), r_int=np.asarray(out[7], float),
                v_int=np.asarray(out[8], float), r_edge=np.asarray(er, float).ravel(), v_edge=np.asarray(ev, float).ravel(),
                N=np.asarray(Nh), pred=pred)


def plot_phase_space(res, galaxy_positional_data, ax=None, title=None):
    """Phase space with the edges and the predicted edge at the median mass."""
    import matplotlib.pyplot as plt
    P = phase_space(res, galaxy_positional_data)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4.5))
    R2 = P['R200']
    if len(P['r_int']):
        ax.scatter(P['r_int'] / R2, P['v_int'], s=6, color='0.75', lw=0, label='interlopers')
    ax.scatter(P['r'] / R2, P['v'], s=6, color='0.35', lw=0, label='members')
    xe = P['r_edge'] / R2
    for s in (1, -1):
        ax.fill_between(xe, s * P['pred'][:, 0], s * P['pred'][:, 2], color='C0', alpha=0.25, lw=0)
        ax.plot(xe, s * P['pred'][:, 1], color='C0', lw=1.2, label='predicted edge' if s == 1 else None)
        ax.plot(xe, s * P['v_edge'], 'o', color='k', ms=4, label=('%s edge' % res['edge_rule']) if s == 1 else None)
    for b in (0.2, 1.0):
        ax.axvline(b, color='0.85', lw=0.8)
    ax.set_xlim(0.1, 1.1)
    ax.set_xlabel(r'$R/r_{200}$')
    ax.set_ylabel(r'$v_{\rm los}$ [km s$^{-1}$]')
    ax.set_title(title or r'$\log_{10} M_{200} = %.3f^{+%.3f}_{-%.3f}$ (bins at $r_{200} = %.2f$ Mpc)' % (
        res['med'], res['hi'] - res['med'], res['med'] - res['lo'], R2), fontsize=10)
    ax.legend(loc='upper right', fontsize=8, frameon=False)
    return ax
