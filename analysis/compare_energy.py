#!/usr/bin/env python3
"""
Compares the rms energy spread along the transit with ASTRA, over the same range
as compare_astra.py (z = -171 to +160 mm), where the whole bunch is still inside
the domain.

    python3 compare_energy.py astra.Zemit.001 cuda_static.Zemit.001 cuda_qs.Zemit.001
"""
import sys
import numpy as np

ZMIN, ZMAX = -0.171, 0.160

def load(p):
    d = np.loadtxt(p)
    d = d[np.argsort(d[:, 0])]
    return d[:, 0], d[:, 4]          # z [m], dE_rms [keV]

za, ea = load(sys.argv[1])
print(f"{'':22} {'dE(-100mm)':>11} {'dE(0)':>8} {'dE(+100mm)':>11} {'dE(+160mm)':>11} "
      f"{'rms diff':>9} {'max diff':>9}")
print(f"{'ASTRA':22} " + " ".join(f"{np.interp(z, za, ea):{w}.4f}"
      for z, w in ((-0.1, 11), (0.0, 8), (0.1, 11), (0.16, 11))) + "   (keV)")
for p in sys.argv[2:]:
    z, e = load(p)
    m = (z >= ZMIN) & (z <= ZMAX)
    ref = np.interp(z[m], za, ea)
    rel = e[m] / ref - 1.0
    # skip the first few mm, where both spreads are the injected 0.18 keV
    late = z[m] > -0.10
    name = p.split("/")[-1].replace(".Zemit.001", "")
    print(f"{name[:22]:22} " + " ".join(f"{np.interp(zz, z, e):{w}.4f}"
          for zz, w in ((-0.1, 11), (0.0, 8), (0.1, 11), (0.16, 11)))
          + f" {100*np.sqrt(np.mean(rel[late]**2)):8.2f}% {100*np.max(np.abs(rel[late])):8.2f}%")
