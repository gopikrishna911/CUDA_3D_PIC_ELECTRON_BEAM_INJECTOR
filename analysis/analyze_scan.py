#!/usr/bin/env python3
"""
Quantify the conducting-boundary contribution to space-charge transport.

The same bunch is tracked through pipes of decreasing radius; ASTRA, which has
no boundary, provides a single free-space reference. The difference is the
image-charge effect, which for a beam of edge radius a in a pipe of radius R is
expected to scale as (a/R)^2.

    python3 analyze_scan.py [scan_dir] [astra_reference]

Outputs the scan table, a least-squares fit of the deviation against (a/R)^2,
and the a/R threshold at which a free-space solver ceases to be accurate to a
given tolerance.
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

TOLERANCES = [0.01, 0.02, 0.05]      # 1%, 2%, 5%


def load_emit(path):
    d = np.loadtxt(path)
    return d[:, 0], d[:, 3], d[:, 5]      # z[m], sigma_x[mm], eps_n[mm.mrad]


def main(scan_dir="scan", astra_ref="astra.Xemit.001"):
    if not os.path.exists(astra_ref):
        print(f"ERROR: free-space reference {astra_ref} not found")
        return
    za, sa, ea = load_emit(astra_ref)
    o = np.argsort(za)
    za, sa, ea = za[o], sa[o], ea[o]

    files = sorted(glob.glob(os.path.join(scan_dir, "cuda_R*.Xemit")),
                   key=lambda f: -int(re.search(r"cuda_R(\d+)", f).group(1)))
    if not files:
        print(f"ERROR: no cuda_R*.Xemit files in {scan_dir}/")
        return

    # Beam edge radius: 2*sigma at the point of maximum excursion, taken from
    # the free-space reference so it is the same number for every pipe radius.
    a_edge = 2.0 * sa.max()
    print(f"free-space reference : {astra_ref}")
    print(f"beam edge a = 2*sigma_x,max = {a_edge:.3f} mm\n")

    rows = []
    for f in files:
        R = int(re.search(r"cuda_R(\d+)", f).group(1))
        zc, sc, ec = load_emit(f)
        o = np.argsort(zc)
        zc, sc, ec = zc[o], sc[o], ec[o]

        zlo, zhi = max(zc.min(), za.min()), min(zc.max(), za.max(), 0.160)
        zg = np.linspace(zlo, zhi, 400)
        sci, sai = np.interp(zg, zc, sc), np.interp(zg, za, sa)
        eci, eai = np.interp(zg, zc, ec), np.interp(zg, za, ea)

        ds = 100.0 * (sci - sai) / sai
        de = 100.0 * (eci - eai) / eai
        # transmission, if the run log is available: points with particle loss
        # are biased (the outermost particles are removed) and are excluded
        trans = 100.0
        logf = os.path.join(scan_dir, f"scan_R{R}.log")
        if os.path.exists(logf):
            m = re.search(r"\(([0-9.]+)% transmission\)", open(logf).read())
            if m:
                trans = float(m.group(1))
        rows.append(dict(R=R, trans=trans, clean=(trans >= 99.999),
                         aR=a_edge / R, aR2=(a_edge / R) ** 2,
                         ds_rms=np.sqrt(np.mean(ds ** 2)), ds_max=np.max(np.abs(ds)),
                         de_rms=np.sqrt(np.mean(de ** 2)), de_max=np.max(np.abs(de)),
                         s_end=sci[-1], s_end_a=sai[-1]))

    print(f"{'R(mm)':>6} {'a/R':>7} {'(a/R)^2':>9} "
          f"{'d_sigma rms':>12} {'d_sigma max':>12} {'d_eps rms':>11} {'d_eps max':>11}")
    for r in rows:
        print(f"{r['R']:>6} {r['aR']:>7.3f} {r['aR2']:>9.4f} "
              f"{r['ds_rms']:>11.2f}% {r['ds_max']:>11.2f}% "
              f"{r['de_rms']:>10.2f}% {r['de_max']:>10.2f}%")

    x = np.array([r["aR2"] for r in rows])
    for key, lab in [("ds_rms", "sigma_x"), ("de_rms", "eps_n")]:
        y = np.array([r[key] for r in rows])
        # deviation should vanish as R -> infinity, so fit through the origin
        k = float(np.sum(x * y) / np.sum(x * x))
        pred = k * x
        ss = 1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
        print(f"\n{lab}: fit  deviation[%] = {k:.2f} * (a/R)^2      R^2 = {ss:.4f}")
        for tol in TOLERANCES:
            aR = np.sqrt(tol * 100.0 / k)
            print(f"   free-space solver accurate to {tol*100:>4.0f}% for a/R < {aR:.3f}"
                  f"   (R > {a_edge/aR:.1f} mm for this beam)")

    np.savetxt(os.path.join(scan_dir, "boundary_scan.csv"),
               np.column_stack([[r["R"] for r in rows], x,
                                [r["ds_rms"] for r in rows],
                                [r["de_rms"] for r in rows]]),
               delimiter=",", comments="",
               header="R_mm,aR_squared,dsigma_rms_pct,deps_rms_pct")
    print(f"\nwrote {scan_dir}/boundary_scan.csv")

    if not HAVE_PLT:
        return
    # Two separate single-panel figures, stacked vertically in the manuscript,
    # so each is legible at single-column width.
    for key, lab, short, title in [
            ("ds_rms", r"$\sigma_x$", "sigma", "RMS beam size"),
            ("de_rms", r"$\epsilon_{n,x}$", "eps", "Normalised rms emittance")]:
        fig, a = plt.subplots(figsize=(6.0, 4.2))
        cl = [r for r in rows if r["clean"]]
        lo = [r for r in rows if not r["clean"]]

        if cl:
            r0 = cl[0]
            xs = np.linspace(0, max(r["aR2"] for r in rows) * 1.08, 100)
            a.plot(xs, r0[key] * xs / r0["aR2"], "-", color="0.65", lw=1.5,
                   label=r"$(a/R)^2$ scaling (image charge)")
            m = np.mean([r[key] for r in cl])
            a.axhline(m, ls="--", color="C0", lw=1.4,
                      label=f"mean of unclipped points, {m:.2f}%")

        a.plot([r["aR2"] for r in cl], [r[key] for r in cl], "o", ms=10,
               color="C3", zorder=5, label="100% transmission")
        if lo:
            a.plot([r["aR2"] for r in lo], [r[key] for r in lo], "o", ms=10,
                   mfc="none", mec="C3", mew=2.0, zorder=5,
                   label="particle loss, excluded")
        # labels above the markers: avoids the horizontal crowding that occurs
        # at small (a/R)^2 where the points are closely spaced
        # The three widest apertures sit within ~25 pt of each other on the
        # axis while the labels are ~33 pt wide, so alternate the height.
        for n, r in enumerate(sorted(rows, key=lambda q: q["aR2"])):
            a.annotate(f"{r['R']} mm", (r["aR2"], r[key]),
                       textcoords="offset points",
                       xytext=(0, 12 if n % 2 == 0 else 28),
                       ha="center", fontsize=9)
        a.set_xlabel(r"$(a/R)^2$")
        a.set_ylabel(f"deviation in {lab} [%]")
        a.set_title(title)
        a.set_xlim(left=0)
        ymax = max(r[key] for r in rows)
        a.set_ylim(0, ymax * 1.42)
        a.legend(fontsize=9, loc="upper left")
        a.grid(alpha=0.3)
        plt.tight_layout()
        out = f"boundary_scan_{short}.png"
        plt.savefig(out, dpi=150)
        plt.close(fig)
        print(f"wrote {out}")


if __name__ == "__main__":
    main(*(sys.argv[1:3] if len(sys.argv) > 2 else
           ([sys.argv[1]] if len(sys.argv) > 1 else [])))
