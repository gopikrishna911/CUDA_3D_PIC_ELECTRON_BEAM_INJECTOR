#!/usr/bin/env python3
"""
Analyse the exit-screen dump written by save_particle_snapshot().

    python3 analyze_exit.py particles_t9999_test2.csv

Computes RMS beam size, RMS normalised emittance and Twiss parameters at the
exit plane, and writes the transverse profile and phase-space figures.

Normalised rms emittance uses the momentum form
    eps_n = sqrt(<x^2><ux^2> - <x ux>^2) / c ,   u = gamma*v
which is correct in the presence of energy spread; the divergence form
eps_n = beta*gamma*sqrt(<x^2><x'^2> - <x x'>^2) assumes all particles share
the same longitudinal momentum and is reported alongside for comparison.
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

C = 299792458.0
REST_ME = 510.99895e3          # eV


def load(path):
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    return dict(x=d[:, 0], y=d[:, 1], z=d[:, 2],
                vx=d[:, 3], vy=d[:, 4], vz=d[:, 5], slice=d[:, 6].astype(int))


def emittance(q, uq, u_all):
    """Normalised rms emittance from position q [m] and proper velocity uq [m/s]."""
    q = q - q.mean()
    uq = uq - uq.mean()
    e2 = (q**2).mean() * (uq**2).mean() - (q * uq).mean()**2
    return np.sqrt(max(e2, 0.0)) / C


def twiss(q, qp):
    q = q - q.mean()
    qp = qp - qp.mean()
    e2 = (q**2).mean() * (qp**2).mean() - (q * qp).mean()**2
    e = np.sqrt(max(e2, 0.0))
    if e == 0:
        return 0.0, 0.0, 0.0
    return (q**2).mean() / e, -(q * qp).mean() / e, e


def main(path):
    p = load(path)
    n = len(p["x"])
    v2 = p["vx"]**2 + p["vy"]**2 + p["vz"]**2
    gam = 1.0 / np.sqrt(1.0 - v2 / C**2)
    ux, uy, uz = gam * p["vx"], gam * p["vy"], gam * p["vz"]
    ke = (gam - 1.0) * REST_ME

    xp, yp = p["vx"] / p["vz"], p["vy"] / p["vz"]
    bg = (gam * np.sqrt(v2) / C).mean()

    sx, sy = p["x"].std(), p["y"].std()
    sr = np.sqrt((p["x"]**2 + p["y"]**2).mean())

    enx = emittance(p["x"], ux, None)
    eny = emittance(p["y"], uy, None)
    enx_div = bg * np.sqrt(max((p["x"]**2).mean() * (xp**2).mean()
                               - ((p["x"] - p["x"].mean()) * (xp - xp.mean())).mean()**2, 0.0))

    bx_, ax_, ex_ = twiss(p["x"], xp)     # twiss() returns (beta, alpha, eps)
    by_, ay_, ey_ = twiss(p["y"], yp)

    print(f"file                     : {path}")
    print(f"macroparticles on screen : {n}")
    print(f"mean kinetic energy      : {ke.mean()/1e3:.3f} keV  (rms spread {ke.std()/1e3:.4f} keV)")
    print(f"mean gamma, beta*gamma   : {gam.mean():.6f}, {bg:.6f}")
    print()
    print(f"RMS size      sigma_x    : {sx*1e3:.4f} mm")
    print(f"              sigma_y    : {sy*1e3:.4f} mm")
    print(f"              sqrt<r^2>  : {sr*1e3:.4f} mm")
    print(f"RMS divergence sigma_x'  : {xp.std()*1e3:.4f} mrad")
    print(f"               sigma_y'  : {yp.std()*1e3:.4f} mrad")
    print()
    print(f"norm. rms emittance (momentum form)")
    print(f"              eps_n,x    : {enx*1e6:.4f} mm-mrad")
    print(f"              eps_n,y    : {eny*1e6:.4f} mm-mrad")
    print(f"norm. rms emittance (divergence form)")
    print(f"              eps_n,x    : {enx_div*1e6:.4f} mm-mrad")
    print(f"  (initial value set in constants.h was 30 mm-mrad)")
    print()
    print(f"Twiss  beta_x = {bx_:.4f} m   alpha_x = {ax_:+.4f}   (alpha ~ 0 means a waist)")
    print(f"       beta_y = {by_:.4f} m   alpha_y = {ay_:+.4f}")

    # Slice-resolved longitudinal structure. 'slice' is the injection timestep, so
    # low slice = bunch head. Longitudinal space charge accelerates the head and
    # decelerates the tail; a hard-edged bunch makes this stronger than a real
    # RF-chopped one, so it is worth seeing how much of the energy spread is a
    # head-tail correlation rather than an uncorrelated spread.
    print()
    print("slice-resolved (slice = injection step; low = bunch head)")
    print(f"{'slice range':>16} {'N':>8} {'<KE> keV':>10} {'rms keV':>9} "
          f"{'sigma_x mm':>11} {'eps_n':>9}")
    edges = np.linspace(p["slice"].min(), p["slice"].max() + 1, 11)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p["slice"] >= lo) & (p["slice"] < hi)
        if m.sum() < 20:
            continue
        es = emittance(p["x"][m], ux[m], None)
        print(f"{int(lo):>7}-{int(hi):<8} {m.sum():>8} {ke[m].mean()/1e3:>10.3f} "
              f"{ke[m].std()/1e3:>9.4f} {p['x'][m].std()*1e3:>11.4f} {es*1e6:>9.3f}")
    corr = np.corrcoef(p["slice"], ke)[0, 1]
    print(f"correlation between slice number and energy: {corr:+.4f}")

    if not HAVE_PLT:
        print("\nmatplotlib not installed - numbers above are complete, figures skipped.")
        print("  install with:  sudo apt install -y python3-matplotlib")
        np.savetxt("exit_phasespace.csv",
                   np.column_stack([p["x"], p["y"], xp, yp]),
                   delimiter=",", header="x[m],y[m],xp[rad],yp[rad]", comments="")
        print("  wrote exit_phasespace.csv so you can plot elsewhere")
        return

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    ax[0].scatter(p["x"]*1e3, p["y"]*1e3, s=0.4, alpha=0.25, lw=0)
    ax[0].set_xlabel("x [mm]"); ax[0].set_ylabel("y [mm]")
    ax[0].set_title(f"Transverse profile at exit\n$\\sigma_x$={sx*1e3:.2f} mm, $\\sigma_y$={sy*1e3:.2f} mm")
    ax[0].set_aspect("equal"); ax[0].grid(alpha=0.3)

    for k, (q, qp, lab, e) in enumerate([(p["x"], xp, "x", enx), (p["y"], yp, "y", eny)]):
        a = ax[k+1]
        a.scatter(q*1e3, qp*1e3, s=0.4, alpha=0.25, lw=0)
        a.set_xlabel(f"{lab} [mm]"); a.set_ylabel(f"{lab}' [mrad]")
        a.set_title(f"{lab}-{lab}' phase space\n$\\epsilon_n$ = {e*1e6:.2f} mm-mrad")
        a.grid(alpha=0.3)

    plt.tight_layout()
    out = "exit_analysis.png"
    plt.savefig(out, dpi=150)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "particles_t9999_test2.csv")
