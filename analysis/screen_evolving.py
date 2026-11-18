#!/usr/bin/env python3
"""
Energy spread of the benchmark bunch from the exact quasi-static E_z of a uniform
cylinder, with the cylinder's radius and length taken from the simulated
envelope at every step (a = 2 sigma_x, L = sqrt(12) z_rms), in a grounded pipe
of radius R or in free space. Particles keep their normalised position u = zeta/L.

    python3 screen_evolving.py <Xemit> <Zemit> R_mm [R_mm ...]   (R = 0: free space)
"""
import sys
import numpy as np
from scipy.special import j0, j1, jn_zeros

EPS0, QE = 8.8541878128e-12, 1.602176634e-19
Q = 0.48496e-9                       # bunch charge, C (2.4248 fC x 200000)
GAM = (50.0e3 + 510.99895e3) / 510.99895e3
ZEND = 0.160
NU = 401
u = np.linspace(-0.5, 0.5, NU)

def ez_modes(k, w, a, L):
    """sum over radial wavenumbers k with weights w (radially averaged E_z / rho)."""
    zeta = u[:, None] * L
    kap = GAM * k[None, :]
    prof = 0.5 * (np.exp(kap * (zeta - L / 2)) - np.exp(-kap * (zeta + L / 2)))
    return (prof * w[None, :]).sum(1)

def ez(a, L, R):
    rho = Q / (np.pi * a * a * L)
    if R > 0:
        jn = jn_zeros(0, 4000); k = jn / R
        cn = 2 * a * j1(k * a) / (k * R * R * j1(jn) ** 2)
        w = cn * (2 * j1(k * a) / (k * a)) / (EPS0 * GAM * k)
    else:
        k = np.linspace(1e-3, 60 / a, 60000); dk = k[1] - k[0]
        ck = a * j1(k * a) / k
        w = k * dk * ck * (2 * j1(k * a) / (k * a)) / (EPS0 * GAM * k)
    return rho * ez_modes(k, w, a, L)

x = np.loadtxt(sys.argv[1]); x = x[np.argsort(x[:, 0])]
zz = np.loadtxt(sys.argv[2]); zz = zz[np.argsort(zz[:, 0])]
zz = zz[zz[:, 0] <= ZEND]
dE0 = zz[0, 4]                       # injected rms spread, keV
for R in [float(r) * 1e-3 for r in sys.argv[3:]]:
    dE = np.zeros(NU)
    for i in range(1, len(zz)):
        s0, s1 = zz[i - 1, 0], zz[i, 0]
        sm = 0.5 * (s0 + s1)
        a = 2e-3 * np.interp(sm, x[:, 0], x[:, 3])
        L = np.sqrt(12) * 1e-3 * 0.5 * (zz[i - 1, 3] + zz[i, 3])
        dE += ez(a, L, R) * (s1 - s0) / 1e3      # eV per e -> keV
    sc = dE.std()
    tot = np.sqrt(sc ** 2 + dE0 ** 2)
    print(f"R = {'free' if R == 0 else f'{R*1e3:.0f} mm':>7}:  space-charge part {sc:.4f} keV, "
          f"with injected {tot:.4f} keV")
