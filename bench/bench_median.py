#!/usr/bin/env python3
"""
Run poisson_bench several times and report the median of each timing.

Single measurements of this benchmark vary by tens of percent on a shared
workstation -- GPU clock ramp, OpenMP team startup, allocator state and other
processes all contribute. Reporting the median of repeated runs is both more
reproducible and the honest thing to state in the paper.

    python3 bench_median.py [n_repeats]
"""
import re
import subprocess
import sys
from statistics import median

SIZES = [32, 64, 96, 128, 160, 192, 224, 256]
ROW = re.compile(r"^\s*(\d+)\s+(\d+)\s+([\d.]+)\s+(\d+)\s+"
                 r"([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+")


def run_once():
    out = subprocess.run(["./poisson_bench"], capture_output=True, text=True).stdout
    res = {}
    for ln in out.split("\n"):
        m = ROW.match(ln)
        if m:
            N = int(m.group(1))
            res[N] = dict(points=int(m.group(2)), omega=float(m.group(3)),
                          sweeps=int(m.group(4)), cpu1=float(m.group(5)),
                          cpuN=float(m.group(6)), gpu=float(m.group(7)))
    return res


def main(reps=3):
    print(f"running poisson_bench {reps} times and taking the median\n")
    runs = []
    for r in range(reps):
        print(f"  repeat {r + 1} of {reps} ...", flush=True)
        runs.append(run_once())

    print(f"\n{'N':>6} {'points':>12} {'omega':>8} {'sweeps':>8} "
          f"{'CPU 1thr':>10} {'CPU 32thr':>10} {'GPU':>9} "
          f"{'vs 1thr':>9} {'vs 32thr':>9} {'GPU spread':>11}")
    rows = []
    for N in SIZES:
        vals = [r[N] for r in runs if N in r]
        if not vals:
            continue
        c1 = median(v["cpu1"] for v in vals)
        cn = median(v["cpuN"] for v in vals)
        g = median(v["gpu"] for v in vals)
        gs = [v["gpu"] for v in vals]
        spread = 100 * (max(gs) - min(gs)) / g if g else 0.0
        rows.append((N, vals[0], c1, cn, g))
        print(f"{N:>6} {vals[0]['points']:>12} {vals[0]['omega']:>8.5f} "
              f"{vals[0]['sweeps']:>8} {c1:>10.4f} {cn:>10.4f} {g:>9.4f} "
              f"{c1 / g:>9.1f} {cn / g:>9.1f} {spread:>10.0f}%")

    print("\nper point per sweep, GPU [ns] -- should be flat except at the "
          "smallest mesh")
    for N, v, c1, cn, g in rows:
        print(f"  N={N:>3}: {1e9 * g / (v['points'] * v['sweeps']):.3f}")

    with open("cpu_gpu_bench_median.txt", "w") as f:
        f.write(f"median of {reps} runs of poisson_bench\n")
        f.write(f"{'N':>6} {'points':>12} {'omega':>8} {'sweeps':>8} "
                f"{'CPU1':>10} {'CPU32':>10} {'GPU':>9} {'vs1':>7} {'vs32':>7}\n")
        for N, v, c1, cn, g in rows:
            f.write(f"{N:>6} {v['points']:>12} {v['omega']:>8.5f} "
                    f"{v['sweeps']:>8} {c1:>10.4f} {cn:>10.4f} {g:>9.4f} "
                    f"{c1 / g:>7.1f} {cn / g:>7.1f}\n")
    print("\nwrote cpu_gpu_bench_median.txt")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
