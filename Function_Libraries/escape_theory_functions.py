"""Theory side of the escape-velocity mass estimate: potentials, escape speeds, halo structure, cosmology.

Escape speeds
    phi_dehnen, v_esc_dehnen
    v_esc_dehnen_qH2      escape speed including the cosmological q(z) H(z)^2 term
Cosmology helpers
    H_z_function, q_z_function, D_A, rho_crit_z, r_eq, r_eq_qH2
Halo structure
    concentration_meta    mass--concentration relation (default 'duffy08_local', Duffy et al. 2008; other models
                          need colossus)
    dehnen_nfwM200_errors map an NFW halo of mass M200 onto the Dehnen profile used for the escape speed. Default
                          (x_min=0.2): fit in r/r200 over 0.2-1 r200, the radial range of the edge data.
                          x_min='phys': the physical-space fit of Rodriguez & Miller (2025), from 0.1 Mpc to r200.
"""
from __future__ import division
import math
from astropy import units as u
import numpy as np
#import pylab as p
import scipy
import scipy.special as ss
import astropy.constants as astroc
#import matplotlib.pyplot as plt
import scipy.integrate as integrate
from scipy.interpolate import interp1d
import os
import pickle
from scipy import interpolate
from scipy.optimize import brentq
import warnings
from scipy.special import gammainc, gamma
######## constants ########
Msun = 1.9891e+30 #kg
c = 299792.458 # km/s


"""""""""""""""""""""""""""""""""""""""""""""
"""""""""""""""""""""""""""""""""""""""""""""
"""""""""""""""""""""""""""""""""""""""""""""
"" 		    ESCAPE VELOCITY PROFILES	   ""
"""""""""""""""""""""""""""""""""""""""""""""
"""""""""""""""""""""""""""""""""""""""""""""
"""""""""""""""""""""""""""""""""""""""""""""

#total mass of a halo from Retana-Montenegro et al. 2012; f-la (8) in terms of masses of the Sun. [Msun]

              
#define Einasto potential profile [(km/s)^2] need to multiply by 3.24077929e-29 to keep units correct


def phi_dehnen(r,mass_0, r_s, gamma):
    """
    Gravitational potential Ψ(r) for a Dehnen profile.
    
    Parameters
    ----------
    r : array_like
        Radius [Mpc].
    mass_0 : float
        Total mass normalization [M_sun].
    r_s : float
        Scale radius [Mpc].
    gamma : float
        Inner slope parameter.
    
    Returns
    -------
    ndarray
        Potential Ψ(r) in [(km/s)^2].
    """
    G_newton = astroc.G.to( u.Mpc *  u.km**2 / u.s**2 / u.solMass).value #Mpc km2/s^2 Msol
    return -G_newton*mass_0/(r_s)*(1.0/(2.0-gamma))*(1.0-(r/(r+r_s))**(2.0-gamma))

def v_esc_dehnen(theta,z,mass_0, r_s, gamma,cosmo_params, case):
    if case == 'Flatw0waCDM':
        omega_M, w0, wa, little_h =cosmo_params 
    elif case == 'FlatwCDM':
        omega_M, w, little_h =cosmo_params 
    elif case == 'wCDM':
        omega_M, omega_DE, w, little_h =cosmo_params 
    elif case == 'LambdaCDM':
        omega_M, omega_DE, little_h =cosmo_params 
    elif case == 'FlatLambdaCDM':
        omega_M,  little_h = cosmo_params
    elif case == 'natural':
        H0, q0, j0 = cosmo_params

    G_newton = astroc.G.to( u.Mpc *  u.km**2 / u.s**2 / u.solMass).value 
    num_phases = 1

    for i in range(num_phases):   
        r = theta[i,:] * D_A(z[i], cosmo_params, case).value

        # Fall back to background model
        H_z = H_z_function(z[i], cosmo_params, case).value
        q_z = q_z_function(z[i], cosmo_params, case)
        if q_z < 0:
            req = r_eq(z[i], mass_0[i],
                              cosmo_params=cosmo_params, case=case).value
            v_esc = (-2.*phi_dehnen(r, mass_0[i], r_s[i], gamma[i])
                     +2.*phi_dehnen(req, mass_0[i], r_s[i], gamma[i])
                     - q_z*(H_z**2.)*(r**2 - req**2))**0.5
        else:
            v_esc = (-2.*phi_dehnen(r, mass_0[i], r_s[i], gamma[i]))**0.5

        if i == 0:
            r_return = r
            v_esc_return = np.array(v_esc)
        else:
            r_return = np.concatenate((r_return,r),axis=None)
            v_esc_return = np.concatenate((v_esc_return, v_esc),axis=None)

    v_esc_return = np.split(np.array(v_esc_return),num_phases)
    v_esc_return = np.reshape(v_esc_return, (num_phases,len(r)))
    r_return = np.split(np.array(r_return),num_phases)
    r_return = np.reshape(r_return,(num_phases,len(r)))
    return r_return, v_esc_return

def v_esc_dehnen_qH2(theta,z,mass_0, r_s, gamma,cosmo_params,case,qH2):
    if case == 'Flatw0waCDM':
        omega_M, w0, wa, little_h =cosmo_params 
    elif case == 'FlatwCDM':
        omega_M, w, little_h =cosmo_params 
    elif case == 'wCDM':
        omega_M, omega_DE, w, little_h =cosmo_params 
    elif case == 'LambdaCDM':
        omega_M, omega_DE, little_h =cosmo_params 
    elif case == 'FlatLambdaCDM':
        omega_M,  little_h = cosmo_params
    elif case == 'natural':
        H0, q0, j0 = cosmo_params

    G_newton = astroc.G.to( u.Mpc *  u.km**2 / u.s**2 / u.solMass).value 
    num_phases = 1

    for i in range(num_phases):   
        r = theta[i,:] * D_A(z[i], cosmo_params, case).value
        if qH2 < 0:                       
            req = r_eq_qH2(z[i], mass_0[i],
                              qH2).value
            v_esc = (-2.*phi_dehnen(r, mass_0[i], r_s[i], gamma[i])
                     +2.*phi_dehnen(req, mass_0[i], r_s[i], gamma[i])
                     - qH2*(r**2 - req**2))**0.5
        else:
            v_esc = (-2.*phi_dehnen(r, mass_0[i], r_s[i], gamma[i]))**0.5

        if i == 0:
            r_return = r
            v_esc_return = np.array(v_esc)
        else:
            r_return = np.concatenate((r_return,r),axis=None)
            v_esc_return = np.concatenate((v_esc_return, v_esc),axis=None)

    v_esc_return = np.split(np.array(v_esc_return),num_phases)
    v_esc_return = np.reshape(v_esc_return, (num_phases,len(r)))
    r_return = np.split(np.array(r_return),num_phases)
    r_return = np.reshape(r_return,(num_phases,len(r)))
    return r_return, v_esc_return


"""""""""""""""""""""""""""""""""""""""""""""
"""""""""""""""""""""""""""""""""""""""""""""
"""""""""""""""""""""""""""""""""""""""""""""
"" 		  HOME GROWN COSMOLOGY 			   ""
"""""""""""""""""""""""""""""""""""""""""""""
"""""""""""""""""""""""""""""""""""""""""""""
"""""""""""""""""""""""""""""""""""""""""""""

# ----------------------------------------------------------------------
# Cosmographic ("natural") expansion in y = z/(1+z).
# Coefficients follow from the Taylor series of a(t) about t0 in
# (H0, q0, j0, s0, l0). Two corrections relative to the printed y-series in
# Bolotin et al. (2015, arXiv:1502.00811), the block following their eq. 3.8:
#   * d_A(y): y^3 coefficient is -(1 - q0 + j0 - 3 q0^2)/6 (sign flipped in print;
#     follows from their own d_L(y) via d_A = d_L (1-y)^2, and from their eq. 3.8)
#   * H(y):   y^4 coefficient includes the d^4H/dz^4 contribution (their eq. 2.51)
# s0 and l0 are not sampled; they are held at the values below.
# ----------------------------------------------------------------------
NATURAL_S0 = 0.0      # snap
NATURAL_L0 = 0.0      # lerk (enters H only, at y^4)
NATURAL_ORDER = 4     # highest power of y kept in H(y) and d_A(y): 3 or 4


def _natural_E_coeffs(q0, j0, s0=None, l0=None, order=None):
    """Coefficients c_k of E(y) = H(y)/H0 = sum_k c_k y^k."""
    s0 = NATURAL_S0 if s0 is None else s0
    l0 = NATURAL_L0 if l0 is None else l0
    order = NATURAL_ORDER if order is None else order
    c = [1.0,
         1.0 + q0,
         1.0 + q0 + 0.5*j0 - 0.5*q0**2,
         (6 + 6*q0 + 3*j0 - 4*q0*j0 - 3*q0**2 + 3*q0**3 - s0) / 6.0,
         (24 + 24*q0 + 12*j0 - 4*j0**2 - 16*q0*j0 + 25*q0**2*j0
          - 12*q0**2 + 12*q0**3 - 15*q0**4 - 4*s0 + 7*q0*s0 + l0) / 24.0]
    return c[:order + 1]


def _natural_dA_coeffs(q0, j0, s0=None, order=None):
    """Coefficients a_k of H0 d_A(y)/c = sum_k a_k y^k."""
    s0 = NATURAL_S0 if s0 is None else s0
    order = NATURAL_ORDER if order is None else order
    a = [0.0,
         1.0,
         -0.5 * (1 + q0),
         -(1 - q0 + j0 - 3*q0**2) / 6.0,
         (-2 + 2*q0 + j0 - 3*q0**2 + 10*q0*j0 - 15*q0**3 + s0) / 24.0]
    return a[:order + 1]


def _natural_E_and_dEdy(z, q0, j0):
    """E(y) = H/H0 and dE/dy for the cosmographic model, y = z/(1+z)."""
    y = z / (1 + z)
    coeffs = _natural_E_coeffs(q0, j0)
    E = sum(ck * y**k for k, ck in enumerate(coeffs))
    dE_dy = sum(k * ck * y**(k - 1) for k, ck in enumerate(coeffs) if k > 0)
    return E, dE_dy


def D_A(z_c, cosmo_params, case):
    """
    Angular diameter distance [Mpc] at redshift z_c.

    case / cosmo_params:
        'FlatLambdaCDM' : (omega_M, little_h)
        'LambdaCDM'     : (omega_M, omega_DE, little_h)
        'FlatwCDM'      : (omega_M, w, little_h)
        'wCDM'          : (omega_M, omega_DE, w, little_h)
        'Flatw0waCDM'   : (omega_M, w0, wa, little_h)   [CPL]
        'natural'       : (H0, q0, j0)                  [cosmographic, y = z/(1+z)]
    """
    if case == 'natural':
        H0, q0, j0 = cosmo_params
        y = z_c / (1 + z_c)
        coeffs = _natural_dA_coeffs(q0, j0)
        return (c / H0) * sum(ak * y**k for k, ak in enumerate(coeffs)) * u.Mpc

    if case == 'FlatLambdaCDM':
        omega_M, little_h = cosmo_params
        omega_K = 0.0
    elif case == 'LambdaCDM':
        omega_M, omega_DE, little_h = cosmo_params
        omega_K = 1.0 - omega_M - omega_DE
    elif case == 'FlatwCDM':
        omega_M, w, little_h = cosmo_params
        omega_K = 0.0
    elif case == 'wCDM':
        omega_M, omega_DE, w, little_h = cosmo_params
        omega_K = 1.0 - omega_M - omega_DE
    elif case == 'Flatw0waCDM':
        omega_M, w0, wa, little_h = cosmo_params
        omega_K = 0.0
    else:
        raise ValueError(f"Unknown case: {case!r}")

    H0 = little_h * 100.0
    chi = integrate.quad(lambda x: H0 / H_z_function(x, cosmo_params, case).value, 0, z_c)[0]  # H0 * comoving distance / c
    if omega_K == 0.0:
        r_z = (c / H0) * chi
    else:
        sk = np.sqrt(abs(omega_K))
        S = np.sinh if omega_K > 0 else np.sin        # open: sinh, closed: sin
        r_z = (c / (H0 * sk)) * S(sk * chi)
    return r_z / (1.0 + z_c) * u.Mpc


def q_z_function(z, cosmo_params, case):
    """
    Deceleration parameter q(z). Same cases/parameters as D_A.
    For 'natural', q = -1 + (1+z) E'(z)/E with E(y) the cosmographic series.
    """
    if case == 'Flatw0waCDM':
        omega_M, w0, wa, little_h = cosmo_params
        omega_DE = 1. - omega_M
        E_z = np.sqrt(omega_M*(1 + z)**3. + (omega_DE*(1 + z)**(3*(1 + w0 + wa))) * np.exp(-(3*wa*z)/(1 + z)))
        omega_M_z = (omega_M * (1+z)**3.) / E_z**2.
        omega_DE_z = (omega_DE*(1+z)**(3*(1+w0+wa)) * np.exp(-3*wa*z/(1+z))) / E_z**2.
        return (omega_M_z + omega_DE_z*(1 + 3*w0 + (3*wa*z/(1+z)))) / 2.

    elif case == 'FlatwCDM':
        omega_M, w, little_h = cosmo_params
        omega_DE = 1. - omega_M
        E_z = np.sqrt(omega_DE * (1+z)**(3. + 3.*w) + omega_M * (1+z)**3.)
        omega_M_z = (omega_M * (1+z)**3.) / E_z**2.
        omega_DE_z = (omega_DE*(1+z)**(3.+3.*w)) / E_z**2.
        return (omega_M_z + omega_DE_z*(1. + 3.*w)) / 2.

    elif case == 'wCDM':
        omega_M, omega_DE, w, little_h = cosmo_params
        omega_K = 1.0 - omega_M - omega_DE
        E_z = np.sqrt(omega_DE * (1+z)**(3. + 3.*w)
                      + omega_M * (1+z)**3. + omega_K * (1+z)**2.)
        omega_M_z = (omega_M * (1+z)**3.) / E_z**2.
        omega_DE_z = (omega_DE*(1+z)**(3.+3.*w)) / E_z**2.
        return (omega_M_z + omega_DE_z*(1. + 3.*w)) / 2.

    elif case == 'LambdaCDM':
        omega_M, omega_DE, little_h = cosmo_params
        E_z = np.sqrt(omega_DE + omega_M * (1+z)**3. + (1. - omega_DE - omega_M) * (1+z)**2.)
        omega_M_z = (omega_M * (1+z)**3.) / E_z**2.
        omega_DE_z = omega_DE / E_z**2.
        return (omega_M_z/2.) - omega_DE_z

    elif case == 'FlatLambdaCDM':
        omega_M, little_h = cosmo_params
        omega_DE = 1. - omega_M
        E_z = np.sqrt(omega_DE + omega_M * (1+z)**3.)
        omega_M_z = (omega_M * (1+z)**3.) / E_z**2.
        omega_DE_z = omega_DE / E_z**2.
        return (omega_M_z/2.) - omega_DE_z

    elif case == 'natural':
        H0, q0, j0 = cosmo_params
        E, dE_dy = _natural_E_and_dEdy(z, q0, j0)
        # (1+z) dE/dz = (1+z) (dE/dy) / (1+z)^2
        return -1.0 + dE_dy / ((1 + z) * E)

    raise ValueError(f"Unknown case: {case!r}")


def H_z_function(z, cosmo_params, case):
    """
    Hubble parameter H(z) [km/s/Mpc] as an astropy Quantity. Same cases/parameters as D_A.
    """
    if case == 'Flatw0waCDM':
        omega_M, w0, wa, little_h = cosmo_params
        omega_DE = 1. - omega_M
        E_z = np.sqrt(omega_M*(1 + z)**3. + (omega_DE*(1 + z)**(3*(1 + w0 + wa))) * np.exp(-(3*wa*z)/(1 + z)))
        H0 = little_h * 100

    elif case == 'FlatwCDM':
        omega_M, w, little_h = cosmo_params
        omega_DE = 1. - omega_M
        E_z = np.sqrt(omega_DE * (1+z)**(3. + 3.*w) + omega_M * (1+z)**3.)
        H0 = little_h * 100

    elif case == 'wCDM':
        omega_M, omega_DE, w, little_h = cosmo_params
        omega_K = 1.0 - omega_M - omega_DE
        E_z = np.sqrt(omega_DE * (1+z)**(3. + 3.*w)
                      + omega_M * (1+z)**3. + omega_K * (1+z)**2.)
        H0 = little_h * 100

    elif case == 'LambdaCDM':
        omega_M, omega_DE, little_h = cosmo_params
        E_z = np.sqrt(omega_DE + omega_M * (1+z)**3. + (1. - omega_DE - omega_M) * (1+z)**2.)
        H0 = little_h * 100

    elif case == 'FlatLambdaCDM':
        omega_M, little_h = cosmo_params
        omega_DE = 1. - omega_M
        E_z = np.sqrt(omega_DE + omega_M * (1+z)**3.)
        H0 = little_h * 100

    elif case == 'natural':
        H0, q0, j0 = cosmo_params
        E_z, _ = _natural_E_and_dEdy(z, q0, j0)

    else:
        raise ValueError(f"Unknown case: {case!r}")

    return H0 * E_z * u.km / u.s / u.Mpc

# ----------------------------------------------------------------------
# Fiducial power-spectrum parameters.
# The nu-based (cosmology-responsive) models need a matter power spectrum,
# which requires sigma8, ns, Ob0 -- parameters your inference does NOT sample.
# We hold them at Planck18 by default. Changing Om0/w0/wa/h still reshapes
# sigma(M) (via the transfer-function shape ~ Om0*h and the growth factor),
# so the concentration remains cosmology-responsive; only the primordial
# spectrum amplitude/tilt/baryon fraction are frozen. Override if you ever
# sample them.
# ----------------------------------------------------------------------


# Module-level cache: {cosmo_key: colossus_cosmology_object}.
# Within a single likelihood call every cluster shares one cosmology, so this
# builds the (expensive) sigma/growth tables ONCE and reuses them; across
# sampler steps the cosmology changes and a new object is built.
#_COSMO_CACHE = {}


def _build_colossus_params(case, cosmo_params, spectrum):
    """Translate (case, cosmo_params) -> a COLOSSUS cosmology parameter dict."""
    s = dict(spectrum)
    _NATURAL_OM0 = 0.30   # fiducial; e.g. 2(1+q0_fid)/3 for q0_fid≈-0.55
    if case == 'Flatw0waCDM':
        omega_M, w0, wa, little_h = cosmo_params
        p = dict(flat=True, Om0=omega_M, de_model='w0wa', w0=w0, wa=wa)

    elif case == 'FlatwCDM':
        omega_M, w, little_h = cosmo_params
        p = dict(flat=True, Om0=omega_M, de_model='w0', w0=w)

    elif case == 'wCDM':
        omega_M, omega_DE, w, little_h = cosmo_params
        p = dict(flat=False, Om0=omega_M, Ode0=omega_DE, de_model='w0', w0=w)

    elif case == 'LambdaCDM':
        omega_M, omega_DE, little_h = cosmo_params
        p = dict(flat=False, Om0=omega_M, Ode0=omega_DE, de_model='lambda')

    elif case == 'FlatLambdaCDM':
        omega_M, little_h = cosmo_params
        p = dict(flat=True, Om0=omega_M, de_model='lambda')

   

    elif case == 'natural':
        H0, q0, j0 = cosmo_params
        little_h = H0 / 100.0
        # Concentration power spectrum uses a FIXED fiducial Om0, not 2(1+q0)/3,
        # which goes non-positive for q0<-1 and yields non-invertible sigma(R).
        p = dict(flat=True, Om0=_NATURAL_OM0, de_model='lambda')

    else:
        raise ValueError(f"Unknown case: {case!r}")

    p['H0'] = 100.0 * little_h
    p.update(s)
    # Ob0 must stay below Om0 for low-Om0 draws
    p['Ob0'] = min(p['Ob0'], 0.9 * p['Om0'])
    return p, little_h


def _get_cosmo(case, cosmo_params, spectrum):
    from colossus.cosmology import cosmology as _cosmology   # only for concentration models other than duffy08_local
    params, little_h = _build_colossus_params(case, cosmo_params, spectrum)
    cosmo = _cosmology.setCosmology("user_cosmo", params)  # one reused name → no growth
    return cosmo, little_h


def _duffy_local(mass, redshift, little_h):
    """Exact original analytic Duffy (2008) branch: c_200c, full sample, WMAP5."""
    A, B, C = 5.71, -0.084, -0.47
    Mpivot = 2e12 / little_h                        # 2e12 h^-1 Msun in physical Msun
    return A * (mass / Mpivot) ** B * (1.0 + redshift) ** C


def concentration_meta(mass, redshift, cosmo_params, case,
                       model='duffy08_local',
                       statistic='median',
                       range_warning=False):
    """
    Mass-concentration relation c_200(M_200c, z).

    Parameters
    ----------
    mass : float or array
        M_200c in physical M_sun (NOT h^-1 M_sun).
    redshift : float or array
        Redshift.
    cosmo_params, case : tuple, str
        Cosmology description, unpacked exactly as in the original function.
    model : str
        'duffy08_local'  -> exact original analytic Duffy branch (default; WMAP5).
        Otherwise any COLOSSUS model, evaluated under the implied cosmology:
        'duffy08','dutton14','diemer19','bhattacharya13','prada12',
        'ludlow16','child18','ishiyama21','klypin16_m','klypin16_nu',...
        (peak-height models -- diemer19, bhattacharya13, ludlow16, ishiyama21,
        prada12 -- are the cosmology-responsive ones.)
    spectrum : dict or None
        Override for {'sigma8','ns','Ob0'} if you ever sample them.
    statistic : str
        'median' or 'mean' (COLOSSUS models only).
    range_warning : bool
        Warn when M/z fall outside a model's calibrated range.

    Returns
    -------
    float or array
        Concentration c_200c.
    """
    spectrum = dict(sigma8=0.8111, ns=0.9649, Ob0=0.0493)
    # Recover little_h for the local Duffy path without touching COLOSSUS.
    if model == 'duffy08_local':
        if case == 'natural':
            little_h = cosmo_params[0] / 100.0
        else:
            little_h = cosmo_params[-1]
        return _duffy_local(mass, redshift, little_h)

    from colossus.halo import concentration as _concentration
    cosmo, little_h = _get_cosmo(case, cosmo_params, spectrum)
    M_colossus = np.asarray(mass, float) * little_h          # Msun -> Msun/h
    c = _concentration.concentration(
        M_colossus, '200c', redshift, model=model,
        statistic=statistic, range_warning=range_warning)
    return c


    
 
    

def r_eq(z,M_tot,cosmo_params, case):
    """
    Returns the  equivalence radius in Mpc for all cosmology cases

    """
    G_newton = astroc.G.to( u.Mpc *  u.km**2 / u.s**2 / u.solMass) #Mpc km2/s^2 kg
    r_eq_cubed = -((G_newton*M_tot) / (q_z_function(z, cosmo_params,case) * H_z_function(z,cosmo_params,case)**2.)) #Mpc ^3
    r_eq = (r_eq_cubed)**(1.0/3.0)# Mpc
    
    return r_eq


def r_eq_qH2(z,M_tot,qH2):
    """
    Equality radius r_eq using a supplied qH2 = q(z) H^2(z).
    
    Parameters
    ----------
    z : float
        Redshift (unused except for consistency of interfaces).
    M : float
        Mass [M_sun].
    qH2 : float
        Value of q(z) H^2(z) [1/Mpc^2] in (km/s)^2/Mpc^2 units.
    
    Returns
    -------
    astropy.units.Quantity
        r_eq in Mpc.
    """
    G_newton = astroc.G.to( u.Mpc *  u.km**2 / u.s**2 / u.solMass) #Mpc km2/s^2 kg
    r_eq_cubed = -((G_newton*M_tot) / (qH2)) #Mpc ^3
    r_eq = (r_eq_cubed)**(1.0/3.0)# Mpc
    
    return r_eq


def rho_crit_z(z,cosmo_params,case):
    """
    Critical density ρ_crit(z).
    
    Parameters
    ----------
    z : float
        Redshift.
    cosmo_params, case : tuple, str
        Cosmology description.
    
    Returns
    -------
    astropy.units.Quantity
        ρ_crit(z) in M_sun / Mpc^3.
    """
    if case == 'Flatw0waCDM':
        omega_M, w0, wa, little_h = cosmo_params
    elif case == 'FlatwCDM':
        omega_M,w, little_h = cosmo_params 
    elif case == 'wCDM':
        omega_M, omega_DE, w,little_h = cosmo_params 
    elif case == 'LambdaCDM':
        omega_M, omega_DE, little_h = cosmo_params 
    elif case == 'FlatLambdaCDM':
        omega_M,  little_h = cosmo_params 
    elif case == 'natural':
        H0, q0, j0 = cosmo_params 
        little_h = H0/100

    G_newton = astroc.G.to( u.Mpc *  u.km**2 / u.s**2 / u.solMass) #Mpc km2/s^2 kg
    H0= 100. * little_h *u.km/u.s/u.Mpc
    rho_crit = 3*(H_z_function(z,cosmo_params,case)**2.0)/(8*np.pi*G_newton)
    
    return rho_crit
           
           
"""""""""""""""""""""""""""""""""""""""""""""
"""""""""""""""""""""""""""""""""""""""""""""
"""""""""""""""""""""""""""""""""""""""""""""
"" 		   DENSITY PROFILES  	           ""
"""""""""""""""""""""""""""""""""""""""""""""
"""""""""""""""""""""""""""""""""""""""""""""
"""""""""""""""""""""""""""""""""""""""""""""


###Nominal NFW Density Profile###


###NFW Density Profile given just M200 and an M-c relation (e.g., Sereno)###


###NFW Density Profile given M200, R200, and concentration###
def rho_nfw(r,m200,r200,c200):
    """
    NFW density (and r^2-weighted integrand) given (M_200, R_200, c_200).
    
    Parameters
    ----------
    r : array_like
        Radius [Mpc].
    m200 : float
        M_200 [M_sun].
    r200 : float
        R_200 [Mpc].
    c200 : float
        Concentration.
    
    Returns
    -------
    ndarray
        ρ_NFW(r) [M_sun / Mpc^3] or r^2 ρ_NFW(r) depending on the function.
    """
    g = (np.log(1+c200) - (c200/(1+c200)))**(-1.)
    rho_s = (m200/(4.*np.pi*r200**3.)) * c200**3. * g
    r_s = r200/c200 #scale radius

    return rho_s / ( (r/r_s) *  (1+ r/r_s)**2.  )


###Nominal Einasto Density Profile###


def rho_dehnen(r,mass_0, r_s, gamma):
    """
    Dehnen density profile ρ(r).
    
    Parameters
    ----------
    r : array_like
        Radius [Mpc].
    mass_0 : float
        Mass normalization [M_sun].
    r_s : float
        Scale radius [Mpc].
    gamma : float
        Inner slope parameter.
    
    Returns
    -------
    ndarray
        ρ_Dehnen(r) [M_sun / Mpc^3].
    """
    return (3.0-gamma)*mass_0*r_s/(r**gamma)/((r+r_s)**(4-gamma))/(4.0*np.pi)


"""""""""""""""""""""""""""""""""""""""""""""
"""""""""""""""""""""""""""""""""""""""""""""
"""""""""""""""""""""""""""""""""""""""""""""
" 		  TOOLS  	                        "
"""""""""""""""""""""""""""""""""""""""""""""
"""""""""""""""""""""""""""""""""""""""""""""
"""""""""""""""""""""""""""""""""""""""""""""


def _dehnen_fit_r200(M200, z, cosmo_params, case, conc_override=None,
                          x_min=0.2, x_max=1.0, n_fit=96):
    """
    r200-space mapping: fit the Dehnen density to the NFW density over x_min..x_max R200 (see dehnen_nfwM200_errors).

    Parameters
    ----------
    M200 : float or Quantity
        Target halo mass [M_sun].
    z : float
        Redshift.
    cosmo_params, case : tuple, str
        Cosmology description.
    conc_override : float, optional
        If provided, use this concentration instead of concentration_meta(M200,z,...).

    Returns
    -------
    tuple
        Best-fit parameters and 1σ uncertainties for the chosen profile.
    """
    rho_crit = rho_crit_z(z, cosmo_params, case)
    R200 = (3 * M200 / (4 * np.pi * 200.0 * rho_crit.value)) ** (1.0 / 3.0)
    conc = (concentration_meta(M200, z, cosmo_params, case)
            if conc_override is None else float(conc_override))
    r_fit = np.linspace(x_min, x_max, n_fit) * R200
    p, _ = scipy.optimize.curve_fit(rho_dehnen, r_fit, rho_nfw(r_fit, M200, R200, conc),
                                    p0=[M200, 0.25 * R200, 0.5], maxfev=20000)
    mass_0, r_s, gamma = p
    return M200, R200, conc, mass_0, r_s, gamma, 0.0, 0.0, 0.0

def _dehnen_fit_physical(M200, z, cosmo_params, case, conc_override=None):
    """
    R25's physical-space mapping: fit the Dehnen density to the NFW density from 0.1 Mpc to R200 (see dehnen_nfwM200_errors).

    Parameters
    ----------
    M200 : float or Quantity
        Target halo mass [M_sun].
    z : float
        Redshift.
    cosmo_params, case : tuple, str
        Cosmology description.
    conc_override : float, optional
        If provided, use this concentration instead of concentration_meta(M200,z,...).

    Returns
    -------
    tuple
        Best-fit parameters and 1σ uncertainties for the chosen profile.
    """
    mass_perc_error = 1e-30
    rho_crit = rho_crit_z(z, cosmo_params, case)
    R200 = (3 * M200 / (4 * np.pi * 200.0 * rho_crit.value)) ** (1.0 / 3.0)

    if conc_override is None:
        conc = concentration_meta(M200, z, cosmo_params, case)
    else:
        conc = float(conc_override)

    r_array_fit = np.arange(0.1, 3, 0.01)
    den_params_guess = [1e15, 0.5, 0.5]

    R200_uncertainty = (R200 / 3.0) * mass_perc_error
    M200_deltaM200_plus = M200 + (M200 * mass_perc_error)
    R200_deltaR200_plus = R200 + R200_uncertainty

    # Keep concentration treatment consistent with the chosen central value
    if conc_override is None:
        c200_deltac200_plus = concentration_meta(M200_deltaM200_plus, z, cosmo_params, case)
    else:
        c200_deltac200_plus = float(conc_override)

    end_r200, = np.where(
        (r_array_fit < round(find_nearest(r_array_fit, R200), 2) + 0.001) &
        (r_array_fit > round(find_nearest(r_array_fit, R200), 2) - 0.001)
    )[0]

    rho_den_params_array = scipy.optimize.curve_fit(
        rho_dehnen,
        r_array_fit[0:end_r200 + 1],
        rho_nfw(r_array_fit[0:end_r200 + 1], M200, R200, conc),
        p0=den_params_guess,
        maxfev=20000
    )

    gamma = rho_den_params_array[0][2]
    r_s = rho_den_params_array[0][1]
    mass_0 = rho_den_params_array[0][0]

    end_r200_plus, = np.where(
        (r_array_fit < round(find_nearest(r_array_fit, R200_deltaR200_plus), 2) + 0.001) &
        (r_array_fit > round(find_nearest(r_array_fit, R200_deltaR200_plus), 2) - 0.001)
    )[0]

    delta_plus_rho_den_params_array = scipy.optimize.curve_fit(
        rho_dehnen,
        r_array_fit[0:end_r200_plus + 1],
        rho_nfw(
            r_array_fit[0:end_r200_plus + 1],
            M200_deltaM200_plus,
            R200_deltaR200_plus,
            c200_deltac200_plus
        ),
        p0=den_params_guess,
        maxfev=20000
    )

    delta_plus_gamma = delta_plus_rho_den_params_array[0][2]
    delta_plus_r_s = delta_plus_rho_den_params_array[0][1]
    delta_plus_mass_0 = delta_plus_rho_den_params_array[0][0]

    sigma_gamma = np.abs(gamma - delta_plus_gamma)
    sigma_r_s = np.abs(r_s - delta_plus_r_s)
    sigma_mass_0 = np.abs(mass_0 - delta_plus_mass_0)

    return M200, R200, conc, mass_0, r_s, gamma, sigma_mass_0, sigma_r_s, sigma_gamma


def dehnen_nfwM200_errors(M200, z, cosmo_params, case, conc_override=None, x_min=0.2, x_max=1.0, n_fit=96):
    """
    Map an NFW halo of mass M200 (concentration from concentration_meta, or conc_override) onto the Dehnen
    profile used for the escape speed.

    x_min = a number (default 0.2): fit in r200 space, over x_min..x_max R200 with n_fit points (_dehnen_fit_r200).
        The default matches Millennium particle escape speeds over 0.2-1 R200 to <1% and has no fixed physical scale.
    x_min = 'phys': R25's mapping, the Dehnen density fitted to the NFW density in physical space from 0.1 Mpc
        to R200 in 0.01 Mpc steps (_dehnen_fit_physical; tested Nov 23 2026 and kept for comparison).

    Returns (M200, R200, conc, mass_0, r_s, gamma, sigma_mass_0, sigma_r_s, sigma_gamma).
    """
    if x_min is None:
        x_min = 0.2
    if isinstance(x_min, str) and x_min.strip().lower() in ('phys', 'physical', 'old'):
        return _dehnen_fit_physical(M200, z, cosmo_params, case, conc_override=conc_override)
    return _dehnen_fit_r200(M200, z, cosmo_params, case, conc_override=conc_override,
                            x_min=float(x_min), x_max=x_max, n_fit=n_fit)


def find_nearest(array,value):
    """
    Return the array value closest to a target.
    
    Parameters
    ----------
    array : array_like
        Input array.
    value : float
        Target value.
    
    Returns
    -------
    scalar
        The element of `array` nearest to `value`.
    """
    idx = (np.abs(array-value)).argmin()
    return array[idx]
