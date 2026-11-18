#!/usr/bin/env python3
"""
Isolate the conducting-wall image force from the off-axis runs.

For each transverse offset the bunch is tracked twice, with space charge on and
off. Within one code the external solenoid field -- including its off-axis
nonlinearity -- is identical in both runs and cancels exactly in the difference,
so

    r_on(z) - r_off(z)

is the space-charge contribution to centroid motion and nothing else. In free
space that difference is identically zero, because a beam exerts no net force on
its own centroid. Any non-zero value is the image force of the conducting wall.

Expected scaling, for a line charge lambda displaced by d in a grounded pipe of
radius R (image line charge -lambda at R^2/d):

    f = e*lambda*d / (2*pi*eps0*(R^2 - d^2))

    python3 analyze_offset.py [offset_scan_dir]
"""
import glob
import os
import re
import sys
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_PLT = True
except ImportError:
    HAVE_PLT = False

R_PIPE = 30.0        # mm
Z_EVAL = 0.160       # m -- last plane where the whole bunch is still inside


def load_r(d, sc, scan_dir):
    fx = os.path.join(scan_dir, f"cuda_d{d}_{sc}.Xemit")
    fy = os.path.join(scan_dir, f"cuda_d{d}_{sc}.Yemit")
    if not (os.path.exists(fx) and os.path.exists(fy)):
        return None
    ax, ay = np.loadtxt(fx), np.loadtxt(fy)
    o = np.argsort(ax[:, 0])
    return ax[o, 0], np.hypot(ax[o, 2], ay[o, 2])      # z[m], |r_centroid|[mm]


def main(scan_dir="offset_scan"):
    ds = sorted({int(re.search(r"cuda_d(\d+)_", f).group(1))
                 for f in glob.glob(os.path.join(scan_dir, "cuda_d*_on.Xemit"))})
    if not ds:
        print(f"no cuda_d*_on.Xemit files in {scan_dir}/")
        return

    print("Centroid displacement at the exit, space charge ON minus OFF.")
    print("The external field cancels in the difference, so this is the")
    print("image force alone. A free-space solver gives identically zero.\n")
    print(f"{'d0(mm)':>7} {'r_off':>9} {'r_on':>9} {'delta':>10} "
          f"{'d/(R^2-d^2)':>13} {'delta/d0':>9}")

    rows = []
    for d in ds:
        a, b = load_r(d, "off", scan_dir), load_r(d, "on", scan_dir)
        if a is None or b is None:
            print(f"{d:>7}   incomplete pair, skipped")
            continue
        za, ra = a
        zb, rb = b
        zlo, zhi = max(za.min(), zb.min()), min(za.max(), zb.max(), Z_EVAL)
        zg = np.linspace(zlo, zhi, 400)
        r_off = np.interp(zg, za, ra)
        r_on = np.interp(zg, zb, rb)
        delta = r_on[-1] - r_off[-1]
        shape = d / (R_PIPE ** 2 - d ** 2)
        rows.append(dict(d=d, r_off=r_off[-1], r_on=r_on[-1], delta=delta,
                         shape=shape, zg=zg, dz=r_on - r_off))
        print(f"{d:>7} {r_off[-1]:>9.4f} {r_on[-1]:>9.4f} {delta:>+10.4f} "
              f"{shape:>13.5f} {100*delta/d:>8.2f}%")

    if len(rows) >= 3:
        x = np.array([r["shape"] for r in rows])
        y = np.array([r["delta"] for r in rows])
        k = float(np.sum(x * y) / np.sum(x * x))       # through the origin
        pred = k * x
        ss = 1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
        print(f"\nfit through origin:  delta[mm] = {k:.4f} * d/(R^2-d^2)"
              f"      R^2 = {ss:.4f}")
        print("(the image-force law predicts a straight line through the origin;")
        print(" a good fit means the measured effect is the wall, not an artifact)")
        for r in rows:
            print(f"   d0 = {r['d']:>2} mm : measured {r['delta']:+.4f}, "
                  f"fit {k*r['shape']:+.4f}, residual "
                  f"{100*(r['delta']-k*r['shape'])/abs(r['delta']):+.1f}%")

    np.savetxt(os.path.join(scan_dir, "offset_summary.csv"),
               np.column_stack([[r["d"] for r in rows],
                                [r["r_off"] for r in rows],
                                [r["r_on"] for r in rows],
                                [r["delta"] for r in rows]]),
               delimiter=",", comments="",
               header="d0_mm,r_off_mm,r_on_mm,delta_mm")
    print(f"\nwrote {scan_dir}/offset_summary.csv")

    if not HAVE_PLT or not rows:
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    for r in rows:
        ax[0].plot(r["zg"] * 1e3, r["dz"], lw=1.6, label=f"$d_0$ = {r['d']} mm")
    ax[0].axhline(0, color="k", lw=0.8, ls="--")
    ax[0].set_xlabel("z [mm]")
    ax[0].set_ylabel(r"$r_{\rm on} - r_{\rm off}$ [mm]")
    ax[0].set_title("Image-force contribution to centroid motion\n(zero in any free-space solver)")
    ax[0].legend(); ax[0].grid(alpha=0.3)

    x = np.array([r["shape"] for r in rows])
    y = np.array([r["delta"] for r in rows])
    if len(rows) >= 2:
        k = float(np.sum(x * y) / np.sum(x * x))
        xs = np.linspace(0, x.max() * 1.05, 100)
        ax[1].plot(xs, k * xs, "-", color="0.6", lw=1.6,
                   label=r"$\propto d/(R^2-d^2)$")
    ax[1].plot(x, y, "o", ms=8, color="C3", label="PIC (on $-$ off)")
    ax[1].axhline(0, color="k", lw=0.8, ls="--")
    for r in rows:
        ax[1].annotate(f"{r['d']} mm", (r["shape"], r["delta"]),
                       textcoords="offset points", xytext=(6, -3), fontsize=8)
    ax[1].set_xlabel(r"$d/(R^2-d^2)$  [mm$^{-1}$]")
    ax[1].set_ylabel(r"exit $\Delta r$ [mm]")
    ax[1].set_title("Scaling against the image-charge law")
    ax[1].legend(); ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("offset_image_force.png", dpi=150)
    print("wrote offset_image_force.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "offset_scan")
