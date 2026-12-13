#!/usr/bin/env python3
"""Plot FreeRKNPU M/N/K sweep CSVs as 3D GFLOPS and latency surfaces.

The inputs are CSVs from scripts/bench_sweep.sh or freerknpu-bench --sweep.
Each backend, mode and M gets one figure with GFLOPS and latency panels.
N and K are the horizontal axes. Requires numpy and matplotlib.
"""
import argparse
import csv
import os
import statistics
import sys
from collections import defaultdict

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError:
    sys.exit("plot_sweep.py needs numpy and matplotlib")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", help="sweep CSV files")
    p.add_argument("--out", default="sweep_plots", help="output directory")
    p.add_argument("--agg", choices=("min", "median", "mean"), default="min")
    p.add_argument("--dpi", type=int, default=120)
    return p.parse_args()


def load(paths):
    rows = []
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            lines = [line for line in f if not line.startswith("#")]
        for row in csv.DictReader(lines):
            try:
                if int(row["error"]) != 0:
                    continue
                rows.append(
                    {
                        "backend": row["backend"],
                        "driver": row["driver"],
                        "mode": row["mode"],
                        "m": int(row["m"]),
                        "n": int(row["n"]),
                        "k": int(row["k"]),
                        "latency_us": float(row["latency_us"]),
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
    return rows


def aggregate(values, how):
    if how == "median":
        return statistics.median(values)
    if how == "mean":
        return statistics.fmean(values)
    return min(values)


def main():
    args = parse_args()
    rows = load(args.inputs)
    if not rows:
        sys.exit("no valid sweep rows")
    os.makedirs(args.out, exist_ok=True)

    cells = defaultdict(list)
    for row in rows:
        key = (row["backend"], row["driver"], row["mode"], row["m"])
        cells[key].append(row)
    all_n = sorted({row["n"] for row in rows})
    all_k = sorted({row["k"] for row in rows})

    for (backend, driver, mode, m), group in sorted(cells.items()):
        n_vals = sorted({row["n"] for row in group})
        k_vals = sorted({row["k"] for row in group})
        latency = np.full((len(k_vals), len(n_vals)), np.nan)
        n_index = {v: i for i, v in enumerate(n_vals)}
        k_index = {v: i for i, v in enumerate(k_vals)}
        for n in n_vals:
            for k in k_vals:
                values = [r["latency_us"] for r in group if r["n"] == n and r["k"] == k]
                if values:
                    latency[k_index[k], n_index[n]] = aggregate(values, args.agg)
        gflops = np.full_like(latency, np.nan)
        for i, k in enumerate(k_vals):
            for j, n in enumerate(n_vals):
                us = latency[i, j]
                if np.isfinite(us) and us > 0:
                    gflops[i, j] = 2.0 * m * n * k / us / 1e3
        X, Y = np.meshgrid(n_vals, k_vals)

        fig = plt.figure(figsize=(12, 4.8))
        for panel, (z, label, cmap) in enumerate(
            ((gflops, "GFLOPS", "viridis"), (latency, "latency (us)", "magma")), start=1
        ):
            ax = fig.add_subplot(1, 2, panel, projection="3d")
            ax.plot_surface(X, Y, z, cmap=cmap, linewidth=0, antialiased=True)
            ax.set_xlabel("N")
            ax.set_ylabel("K")
            ax.set_zlabel(label)
            ax.set_xlim(min(all_n), max(all_n))
            ax.set_ylim(min(all_k), max(all_k))
            ax.set_title(f"M={m} {label}")
        fig.suptitle(f"{backend} driver={driver} mode={mode} M={m} ({args.agg} latency)")
        fig.tight_layout()
        name = f"sweep_{backend}_{mode}_m{m}.png".replace("/", "_").replace(" ", "_")
        path = os.path.join(args.out, name)
        fig.savefig(path, dpi=args.dpi)
        plt.close(fig)
        print(f"[ok] {path}")


if __name__ == "__main__":
    main()
