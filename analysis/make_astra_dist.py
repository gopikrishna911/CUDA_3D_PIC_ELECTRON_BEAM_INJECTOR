#!/usr/bin/env python3
"""
Write the benchmark initial distribution in ASTRA's particle-file format.

The same file is read by ASTRA and by the CUDA code, so the two codes start from
bit-identical particles and any difference in the result is due to the physics
models, not to sampling.

ASTRA format (manual Table 1), Fortran 1P,8E12.4,2I4 :
  x[m] y[m] z[m] px[eV/c] py[eV/c] pz[eV/c] clock[ns] q[nC] index status
The first line is the reference particle in ABSOLUTE coordinates; for all other
lines z, pz and clock are given RELATIVE to the reference particle.
index 1 = electron, status 5 = standard particle being tracked.

Benchmark case: the fully formed bunch, present all at once, occupying
z in [-201, -9.2] mm so that it fits the CUDA domain exactly at t = 0.

    python3 make_astra_dist.py [n_particles]
"""
import sys
import numpy as np

# ---- must match constants.h ----
C        = 299792458.0
M_E      = 9.109383714e-31
E_CHG    = 1.60217663e-19
K_B      = 1.380649e-23
REST_ME  = 510.99895e3          # eV
T0       = 50.0e3               # eV
GAMMA0   = (T0 + REST_ME) / REST_ME
BETA0    = np.sqrt(GAMMA0**2 - 1.0) / GAMMA0
R0_BEAM  = 4.0e-3               # m
BEAM_EMIT = 30.0e-6             # normalised rms emittance, m-rad
TEMP     = 1350.0               # K
I_PEAK   = 1.0                  # A
BUNCH_T  = (60.0 / 360.0) / 107.5e6   # s, 60 deg of 107.5 MHz
H        = 0.402                # m, domain length

# Benchmark bunch: 60 mm long, sitting entirely upstream of the solenoid core
# (which spans |z| < 125 mm) so that every particle traverses the full field,
# as in the production case. The line charge density -- and hence the peak
# current -- is identical to the 1 A production bunch; only the total charge is
# smaller because the bunch is shorter.
BUNCH_LEN = 0.060               # m
Z_TAIL    = -0.201              # m, upstream end sits at the domain entrance

SEED = 20260101                 # fixed so the case is reproducible


def main(npart=200000):
    rng = np.random.default_rng(SEED)

    bunch_len  = BUNCH_LEN
    z_tail     = Z_TAIL
    z_head     = z_tail + bunch_len
    z_ref      = 0.5 * (z_head + z_tail)
    # same line charge density as the 1 A production bunch
    lam        = I_PEAK / (BETA0 * C)            # C/m
    q_total_nC = lam * bunch_len * 1e9

    # transverse: uniform disc of radius R0_BEAM  =>  sigma_x = R0/2
    r     = R0_BEAM * np.sqrt(rng.random(npart))
    theta = 2.0 * np.pi * rng.random(npart)
    x, y  = r * np.cos(theta), r * np.sin(theta)

    # longitudinal: uniform (flat-top current profile)
    z = rng.uniform(z_tail, z_head, npart)

    # momenta
    sigma_th = np.sqrt(K_B * TEMP / M_E)
    vz = BETA0 * C + rng.normal(0.0, sigma_th, npart)
    sigma_v = BEAM_EMIT * vz * 2.0 / (BETA0 * GAMMA0 * R0_BEAM)
    vx = rng.normal(0.0, 1.0, npart) * sigma_v
    vy = rng.normal(0.0, 1.0, npart) * sigma_v

    v2  = vx**2 + vy**2 + vz**2
    gam = 1.0 / np.sqrt(1.0 - v2 / C**2)
    k   = gam * M_E * C / E_CHG                  # SI velocity -> eV/c
    px, py, pz = k * vx, k * vy, k * vz

    # reference particle: bunch centre, mean momentum, absolute coordinates
    pz_ref = GAMMA0 * M_E * C / E_CHG * (BETA0 * C)
    q_each = q_total_nC / npart

    lines = ["%12.4E%12.4E%12.4E%12.4E%12.4E%12.4E%12.4E%12.4E%4d%4d" %
             (0.0, 0.0, z_ref, 0.0, 0.0, pz_ref, 0.0, q_each, 1, 5)]
    for i in range(npart):
        lines.append("%12.4E%12.4E%12.4E%12.4E%12.4E%12.4E%12.4E%12.4E%4d%4d" %
                     (x[i], y[i], z[i] - z_ref, px[i], py[i], pz[i] - pz_ref,
                      0.0, q_each, 1, 5))

    with open("bench.ini", "w") as f:
        f.write("\n".join(lines) + "\n")

    eps = np.sqrt(np.mean(x**2) * np.mean((gam * vx / C)**2)
                  - np.mean(x * gam * vx / C)**2)
    print(f"wrote bench.ini : {npart} particles + 1 reference")
    print(f"  total charge        {q_total_nC:.4f} nC   ({q_each*1e6:.4f} fC each)")
    print(f"  => set macro_fac    = {q_each*1e-9/1.60217663e-19:.6e} in constants.h")
    print(f"  bunch length        {bunch_len*1e3:.2f} mm   z = {z_tail*1e3:.1f} .. {z_head*1e3:.1f} mm")
    print(f"  line charge density {lam*1e9:.4f} nC/m  -> peak current {lam*BETA0*C:.4f} A")
    print(f"  reference z         {z_ref*1e3:.2f} mm,  pz_ref = {pz_ref/1e3:.3f} keV/c")
    print(f"  sigma_x             {x.std()*1e3:.4f} mm  (expect R0/2 = {R0_BEAM/2*1e3:.3f})")
    print(f"  sigma_x'            {(vx/vz).std()*1e3:.3f} mrad")
    print(f"  eps_n,x             {eps*1e6:.4f} mm-mrad  (target {BEAM_EMIT*1e6:.1f})")
    print(f"  mean kinetic energy {((gam-1)*REST_ME).mean()/1e3:.4f} keV")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200000)
