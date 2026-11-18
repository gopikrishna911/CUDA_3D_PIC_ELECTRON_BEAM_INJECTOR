#!/usr/bin/env python3
"""
Compare the CUDA PIC code against ASTRA on the shared benchmark case.

Both codes tracked the identical particle file (bench.ini) through the identical
solenoid map (solenoid_6100.dat) and wrote statistics in ASTRA's Xemit format:

    z[m]  t[ns]  x_avg[mm]  x_rms[mm]  xp_rms[mrad]  eps_n[mm.mrad]  <x*xp>[mrad]

    python3 compare_astra.py [cuda.Xemit.001] [astra.Xemit.001]

Physics note: ASTRA's space-charge solver works in free space, while the CUDA
code imposes a grounded conducting wall at r = R. For sigma_x <~ 4 mm in a
30 mm pipe the image-charge contribution scales as (a/R)^2 ~ 2%, so agreement
at the few-percent level is the expected result, not a defect.
"""
import sys
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_PLT = True
except ImportError:
    HAVE_PLT = False

R_PIPE = 0.030


def load(path):
    d = np.loadtxt(path)
    return dict(z=d[:, 0], t=d[:, 1], xavg=d[:, 2], xrms=d[:, 3],
                xprms=d[:, 4], eps=d[:, 5], xxp=d[:, 6])


def main(fc="cuda.Xemit.001", fa="astra.Xemit.001"):
    c, a = load(fc), load(fa)
    print(f"CUDA  : {len(c['z']):5d} records, z = {c['z'][0]*1e3:+7.1f} .. {c['z'][-1]*1e3:+7.1f} mm")
    print(f"ASTRA : {len(a['z']):5d} records, z = {a['z'][0]*1e3:+7.1f} .. {a['z'][-1]*1e3:+7.1f} mm")

    # Compare only where both codes still hold the whole bunch. Once particles
    # start leaving the CUDA domain its average is taken over a shrinking set.
    zlo = max(c["z"].min(), a["z"].min())
    # The bunch grows to ~72 mm full length, so its head crosses z = +H/2 once
    # the centre passes ~+165 mm. Beyond that the CUDA average is taken over a
    # shrinking set of particles while Astra still holds all of them.
    zhi = min(c["z"].max(), a["z"].max(), 0.160)
    zg = np.linspace(zlo, zhi, 400)

    def interp(d, key):
        o = np.argsort(d["z"])
        return np.interp(zg, d["z"][o], d[key][o])

    out = {}
    for key, label, unit in [("xrms", "sigma_x", "mm"),
                             ("eps", "eps_n,x", "mm.mrad"),
                             ("xprms", "sigma_x'", "mrad")]:
        cc, aa = interp(c, key), interp(a, key)
        rel = 100.0 * (cc - aa) / np.maximum(np.abs(aa), 1e-12)
        out[key] = (cc, aa, rel)
        print(f"\n{label} [{unit}]")
        print(f"  CUDA  start {cc[0]:9.4f}   end {cc[-1]:9.4f}   min {cc.min():9.4f}  max {cc.max():9.4f}")
        print(f"  ASTRA start {aa[0]:9.4f}   end {aa[-1]:9.4f}   min {aa.min():9.4f}  max {aa.max():9.4f}")
        print(f"  difference:  rms {np.sqrt(np.mean(rel**2)):6.2f}%   "
              f"max {np.max(np.abs(rel)):6.2f}% at z = {zg[np.argmax(np.abs(rel))]*1e3:+.1f} mm")

    print(f"\nsampled comparison over z = {zlo*1e3:+.1f} .. {zhi*1e3:+.1f} mm")
    print(f"{'z [mm]':>9} {'sig_x CUDA':>11} {'sig_x ASTRA':>12} {'diff':>8} "
          f"{'eps CUDA':>10} {'eps ASTRA':>10} {'diff':>8}")
    for zz in np.linspace(zlo, zhi, 13):
        i = np.argmin(np.abs(zg - zz))
        print(f"{zg[i]*1e3:9.1f} {out['xrms'][0][i]:11.4f} {out['xrms'][1][i]:12.4f} "
              f"{out['xrms'][2][i]:7.2f}% {out['eps'][0][i]:10.3f} {out['eps'][1][i]:10.3f} "
              f"{out['eps'][2][i]:7.2f}%")

    np.savetxt("benchmark_comparison.csv",
               np.column_stack([zg, out["xrms"][0], out["xrms"][1],
                                out["eps"][0], out["eps"][1]]),
               delimiter=",", comments="",
               header="z_m,sigma_x_cuda_mm,sigma_x_astra_mm,eps_n_cuda,eps_n_astra")
    print("\nwrote benchmark_comparison.csv")

    if not HAVE_PLT:
        print("matplotlib not installed; figure skipped")
        return

    fig, ax = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for k, (key, lab) in enumerate([("xrms", r"$\sigma_x$ [mm]"),
                                    ("eps", r"$\epsilon_{n,x}$ [mm mrad]")]):
        cc, aa, rel = out[key]
        ax[0, k].plot(zg * 1e3, aa, "-",  lw=2.5, color="0.55", label="ASTRA")
        ax[0, k].plot(zg * 1e3, cc, "--", lw=1.6, color="C3",  label="GPU PIC")
        ax[0, k].set_ylabel(lab); ax[0, k].legend(); ax[0, k].grid(alpha=0.3)
        ax[1, k].plot(zg * 1e3, rel, "-", lw=1.4, color="C0")
        ax[1, k].axhline(0, color="k", lw=0.6)
        ax[1, k].set_ylabel("difference [%]"); ax[1, k].set_xlabel("z [mm]")
        ax[1, k].grid(alpha=0.3)
    ax[0, 0].set_title("RMS beam size")
    ax[0, 1].set_title("Normalised rms emittance")
    plt.tight_layout()
    plt.savefig("benchmark_astra.png", dpi=150)
    print("wrote benchmark_astra.png")


if __name__ == "__main__":
    main(*(sys.argv[1:3] if len(sys.argv) > 2 else []))
