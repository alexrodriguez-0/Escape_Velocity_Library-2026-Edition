"""Edge rules for the escape-velocity mass estimate (Rodriguez et al. 2026).

The edge in each radial bin is built from the bin's members, with no tuned parameter:

  max   the fastest member of the bin (|v_los| maximum), at that galaxy's radius. This is the paper's rule, and the
        Z_v calibration in AGAMA_Zv_calibration/ is built for it (from the fastest bound member of AGAMA halos).
  bag   bootstrap-aggregated maximum: the expected fastest member of a bootstrap resample of the bin. This is an
        L-statistic on the bin's members ordered by |v_los|, with weights
            w_k = ((n-k+1)/n)^n - ((n-k)/n)^n        (k = 1 the fastest of n members; 0.63, 0.23, 0.09, ... for large n),
        and the edge radius is weighted the same way. Kept for comparison only.

Each rule needs a Z_v calibration built with the same rule. Bagged edges sit below the fastest member, so using them
with the calibration shipped here biases the masses low (by about 0.07 dex in Millennium).

patch_get_edge(rule) makes ClusterDataHandler.get_edge return the rule's edges; escape_mass.configure() calls it.
"""
import numpy as np

RULES = ('max', 'bag')

_ORIG = None


def galaxy_edges(r, v, bin_edges, rule='bag', min_in_bin=1, last_closed=True):
    """Per-bin bagged edges from galaxies (bins as get_edge: half-open, the last one closed).

    Returns (edge, r_edge, N): the edge speed and its radius in each bin, and the number of members per bin."""
    if rule != 'bag':
        raise ValueError("galaxy_edges builds the 'bag' edge only")
    r, av = np.asarray(r, float), np.abs(np.asarray(v, float))
    nb = len(bin_edges) - 1
    edge, r_edge, N = np.full(nb, np.nan), np.full(nb, np.nan), np.zeros(nb, int)
    for i in range(nb):
        hi_ok = (r <= bin_edges[i + 1]) if (last_closed and i == nb - 1) else (r < bin_edges[i + 1])
        w = np.where((r >= bin_edges[i]) & hi_ok)[0]
        N[i] = w.size
        if w.size < max(1, min_in_bin):
            continue
        o = w[np.argsort(-av[w])]
        n = o.size
        k = np.arange(1, n + 1)
        wk = ((n - k + 1) / n) ** n - ((n - k) / n) ** n
        edge[i], r_edge[i] = float(np.sum(wk * av[o])), float(np.sum(wk * r[o]))
    return edge, r_edge, N


def patch_get_edge(rule):
    """Make ClusterDataHandler.get_edge return the edges of the rule ('max' restores the library's fastest-member edges).

    The patched method calls the library's get_edge with NON_INC=False and smooth=False and then replaces each bin's
    edge and edge radius by the rule's."""
    global _ORIG
    import astropy.units as u
    import escape_analysis_functions as EAF
    if rule not in RULES:
        raise ValueError('edge rule must be one of %s' % (RULES,))
    if _ORIG is None:
        _ORIG = EAF.ClusterDataHandler.get_edge
    if rule == 'max':
        EAF.ClusterDataHandler.get_edge = _ORIG
        return rule

    def get_edge(self, bins, galaxy_r, galaxy_v, cl_z, R200, min_r, max_r, cut, cosmo_params, case, NON_INC=False,
                 smooth=False, **kw):
        out = _ORIG(self, bins, galaxy_r, galaxy_v, cl_z, R200, min_r, max_r, cut, cosmo_params, case, False, False, **kw)
        vr, theta, vdat, N = out
        edges_r = np.linspace(min_r * R200, max_r * R200, bins + 1)
        gr, gv = np.asarray(galaxy_r, float), np.asarray(galaxy_v, float)
        m = np.isfinite(gr) & np.isfinite(gv) & (np.abs(gv) < float(cut))
        m &= (gr >= edges_r[0]) & (gr <= edges_r[-1])
        e, re, _ = galaxy_edges(gr[m], gv[m], edges_r, rule, min_in_bin=kw.get('min_in_bin', 5))
        ok = np.isfinite(re)
        rr = np.asarray(vr, float).reshape(-1).copy()
        rr[ok] = re[ok]
        th = ((rr * u.Mpc) / EAF.D_A(cl_z, cosmo_params, case)) * u.rad
        return rr.reshape(1, bins), th.to(u.arcmin).reshape(1, bins), e.reshape(1, bins), N

    EAF.ClusterDataHandler.get_edge = get_edge
    return rule
