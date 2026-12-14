#!/usr/bin/env python3
"""Plot FreeRKNPU M/N/K sweep CSVs.

Each backend, mode and M gets one figure with GFLOPS and latency surfaces.
Log-log roofline charts use green for FreeRKNPU, red for RKNN, squares for
prepared weights and circles for unprepared weights. Pass --input once per
CSV. Requires numpy and matplotlib.
"""
import argparse
import csv
import math
import os
import sys
from collections import defaultdict

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError:
    sys.exit("bench_plot.py needs numpy and matplotlib")

# LPDDR4X at 2112 MHz on a 64-bit bus: 2112e6 * 8 bytes * 2 (DDR) / 1e9.
# This is the whole-interface theoretical peak, not the NPU-accessible peak.
THEORETICAL_DDR_GBPS = 33.792

FREE_COLOR = "#16A34A"
ROCKET_COLOR = "#2563EB"
RKNN_COLOR = "#DC2626"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="CSV",
        help="sweep CSV (repeatable)",
    )
    p.add_argument("--output", default="sweep_plots", metavar="DIR", help="output directory")
    return p.parse_args()


def load(paths):
    rows = []
    clocks = set()
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            lines = []
            for line in f:
                if line.startswith("#"):
                    for token in line.split():
                        if token.startswith("clocks="):
                            clocks.add(token.split("=", 1)[1])
                    continue
                lines.append(line)
        for row in csv.DictReader(lines):
            try:
                if int(row["error"]) != 0:
                    continue
                m = int(row["m"])
                n = int(row["n"])
                k = int(row["k"])
                latency_us = float(row["latency_us"])
                if m <= 0 or n <= 0 or k <= 0 or not math.isfinite(latency_us) or latency_us <= 0:
                    continue
                rows.append(
                    {
                        "backend": row["backend"],
                        "driver": row["driver"],
                        "mode": row["mode"],
                        "m": m,
                        "n": n,
                        "k": k,
                        "latency_us": latency_us,
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
    return rows, clocks


def tensor_flops(row):
    return 2.0 * row["m"] * row["n"] * row["k"]


def logical_bytes(row):
    return 2.0 * row["m"] * row["k"] + 2.0 * row["n"] * row["k"] + 4.0 * row["m"] * row["n"]


def arithmetic_intensity(row):
    return tensor_flops(row) / logical_bytes(row)


def achieved_gflops(row):
    return tensor_flops(row) / row["latency_us"] / 1e3


def intensity_points(rows):
    cells = defaultdict(list)
    for row in rows:
        cells[(row["mode"], row["m"], row["n"], row["k"])].append(row["latency_us"])
    return [
        {"mode": mode, "m": m, "n": n, "k": k, "latency_us": min(values)}
        for (mode, m, n, k), values in cells.items()
    ]


def best_per_m(points):
    best = {}
    for point in points:
        key = (point["mode"], point["m"])
        if key not in best or achieved_gflops(point) > achieved_gflops(best[key]):
            best[key] = point
    return list(best.values())


def clock_label(clocks):
    return ", ".join(sorted(clocks)) if clocks else "unknown"


def upper_envelope(points):
    # Prepared mode removes the per-call weight pack. The empirical line is
    # the upper envelope of the measured prepared points, so its ridge is a
    # measured point rather than an intersection of fitted ceilings.
    prepared = sorted(
        [point for point in points if point["mode"] == "prepared"] or points,
        key=arithmetic_intensity,
    )
    envelope = []
    best = 0.0
    for point in prepared:
        gflops = achieved_gflops(point)
        if gflops > best:
            envelope.append(point)
            best = gflops
    return envelope


def backend_style(backend, driver, multi_driver=False):
    if backend == "rknn" or driver == "rknnrt":
        return RKNN_COLOR, "--"
    if multi_driver and driver == "rocket":
        return ROCKET_COLOR, "-."
    return FREE_COLOR, "-"


def backend_name(backend, driver="", multi_driver=False):
    base = "RKNN" if backend == "rknn" else "FreeRKNPU"
    if multi_driver and driver and backend != "rknn":
        return f"{base} ({driver})"
    return base


def x_axis_limits(points):
    ais = [arithmetic_intensity(point) for point in points]
    return min(ais) / 1.1, max(ais) * 1.1


def y_axis_limits(points, compute):
    ys = [achieved_gflops(point) for point in points]
    return min(ys) / 1.25, max(max(ys), compute) * 1.22


def draw_envelope(ax, envelope, color, linestyle, label):
    if not envelope:
        return
    xs = [arithmetic_intensity(point) for point in envelope]
    ys = [achieved_gflops(point) for point in envelope]
    ax.plot(xs, ys, color=color, linestyle=linestyle, linewidth=2.0, label=label, zorder=2)


def label_ridge(ax, ridge, name, color, offset, horizontal_alignment):
    ai = arithmetic_intensity(ridge)
    gflops = achieved_gflops(ridge)
    ax.annotate(
        f"{name} ridge, M={ridge['m']}\nAI {ai:.1f}, {gflops:.0f} GF/s",
        xy=(ai, gflops),
        xytext=offset,
        textcoords="offset points",
        ha=horizontal_alignment,
        va="bottom",
        fontsize=8,
        color=color,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=color, linewidth=0.6, alpha=0.9),
        arrowprops=dict(arrowstyle="-", color=color, linewidth=0.7, shrinkA=0, shrinkB=4),
        zorder=5,
    )


def style_roofline(ax, x_lo, x_hi, y_lo, y_hi, clocks, legend_size):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("Arithmetic intensity (FLOP/byte, logical)")
    ax.set_ylabel("Achieved performance (GFLOP/s)")
    ax.set_title("RK3588 NPU Roofline")
    ax.grid(True, which="major", color="0.92", linewidth=0.6)
    ax.grid(False, which="minor")
    ax.legend(fontsize=legend_size, loc="lower right", framealpha=0.95)
    fig = ax.figure
    fig.text(
        0.01,
        0.01,
        "Arithmetic intensity uses logical tensor bytes.\n"
        "The empirical line connects the fastest prepared point per M; segments are interpolated. The diamond and label mark the ridge.\n"
        "RKNN timing is the runtime call only; FreeRKNPU includes packing and output.\n"
        f"Not validated ceilings. Clocks: {clock_label(clocks)}.",
        fontsize=8,
        va="bottom",
    )
    fig.tight_layout(rect=(0, 0.085, 1, 1))


def plot_intensity(rows, output, clocks):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["backend"], row["driver"])].append(row)
    for (backend, driver), group in sorted(groups.items()):
        points = intensity_points(group)
        scatter_points = best_per_m(points)
        color, linestyle = backend_style(backend, driver)
        name = backend_name(backend)
        x_lo, x_hi = x_axis_limits(scatter_points)
        envelope = upper_envelope(scatter_points)
        compute = max(achieved_gflops(point) for point in envelope)
        y_lo, y_hi = y_axis_limits(scatter_points, compute)

        fig, ax = plt.subplots(figsize=(8, 6))
        for mode, marker in (("unprepared", "o"), ("prepared", "s")):
            subset = [point for point in scatter_points if point["mode"] == mode]
            if not subset:
                continue
            ax.scatter(
                [arithmetic_intensity(point) for point in subset],
                [achieved_gflops(point) for point in subset],
                marker=marker,
                s=44,
                color=color,
                edgecolors="0.2",
                linewidths=0.5,
                label=f"{name} {mode}",
                zorder=3,
            )
        draw_envelope(ax, envelope, color, linestyle, f"{name} empirical envelope")
        ridge = max(envelope, key=achieved_gflops)
        ax.scatter(
            [arithmetic_intensity(ridge)],
            [achieved_gflops(ridge)],
            marker="D",
            s=64,
            facecolors="none",
            edgecolors=color,
            linewidths=1.5,
            zorder=4,
            label=f"{name} measured ridge (M={ridge['m']})",
        )
        label_ridge(ax, ridge, name, color, (-10, 8), "right")
        ax.plot(
            [x_lo, x_hi],
            [THEORETICAL_DDR_GBPS * x_lo, THEORETICAL_DDR_GBPS * x_hi],
            color="0.55",
            linestyle=":",
            linewidth=0.8,
            label="Theoretical DDR 33.8 GB/s",
            zorder=1,
        )
        style_roofline(ax, x_lo, x_hi, y_lo, y_hi, clocks, legend_size=9)
        path = os.path.join(output, f"roofline_{driver}.png")
        fig.savefig(path, dpi=120)
        plt.close(fig)
        print(f"[ok] {path}")


def plot_comparison(rows, output, clocks):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["backend"], row["driver"])].append(row)
    if len(groups) < 2:
        return

    groups_points = {key: intensity_points(group) for key, group in groups.items()}
    free_drivers = {driver for backend, driver in groups_points if backend != "rknn"}
    multi_driver = len(free_drivers) > 1
    all_scatter = [point for points in groups_points.values() for point in best_per_m(points)]
    envelopes = {key: upper_envelope(best_per_m(points)) for key, points in groups_points.items()}
    computes = [max(achieved_gflops(point) for point in envelope) for envelope in envelopes.values()]
    x_lo, x_hi = x_axis_limits(all_scatter)
    y_lo, y_hi = y_axis_limits(all_scatter, max(computes))

    fig, ax = plt.subplots(figsize=(9, 6.5))
    for (backend, driver), points in sorted(groups_points.items()):
        scatter_points = best_per_m(points)
        color, _ = backend_style(backend, driver, multi_driver)
        name = backend_name(backend, driver, multi_driver)
        for mode, marker in (("unprepared", "o"), ("prepared", "s")):
            subset = [point for point in scatter_points if point["mode"] == mode]
            if not subset:
                continue
            ax.scatter(
                [arithmetic_intensity(point) for point in subset],
                [achieved_gflops(point) for point in subset],
                marker=marker,
                s=44,
                color=color,
                edgecolors="0.2",
                linewidths=0.5,
                label=f"{name} {mode}",
                zorder=3,
            )
    for (backend, driver), points in sorted(groups_points.items()):
        color, linestyle = backend_style(backend, driver, multi_driver)
        name = backend_name(backend, driver, multi_driver)
        envelope = envelopes[(backend, driver)]
        draw_envelope(ax, envelope, color, linestyle, f"{name} empirical envelope")
        ridge = max(envelope, key=achieved_gflops)
        ax.scatter(
            [arithmetic_intensity(ridge)],
            [achieved_gflops(ridge)],
            marker="D",
            s=64,
            facecolors="none",
            edgecolors=color,
            linewidths=1.5,
            zorder=4,
            label=f"{name} measured ridge (M={ridge['m']})",
        )
        if backend == "rknn":
            label_ridge(ax, ridge, name, color, (-10, 12), "right")
        elif multi_driver and driver == "rocket":
            label_ridge(ax, ridge, name, color, (-10, -24), "right")
        else:
            label_ridge(ax, ridge, name, color, (-10, 8), "right")
    ax.plot(
        [x_lo, x_hi],
        [THEORETICAL_DDR_GBPS * x_lo, THEORETICAL_DDR_GBPS * x_hi],
        color="0.55",
        linestyle=":",
        linewidth=0.8,
        label="Theoretical DDR 33.8 GB/s",
        zorder=1,
    )
    style_roofline(ax, x_lo, x_hi, y_lo, y_hi, clocks, legend_size=8.5)
    path = os.path.join(output, "roofline_compare.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[ok] {path}")


def main():
    args = parse_args()
    rows, clocks = load(args.input)
    if not rows:
        sys.exit("no valid sweep rows")
    os.makedirs(args.output, exist_ok=True)
    label = clock_label(clocks)

    cells = defaultdict(list)
    for row in rows:
        key = (row["backend"], row["driver"], row["mode"], row["m"])
        cells[key].append(row)
    all_n = sorted({row["n"] for row in rows})
    all_k = sorted({row["k"] for row in rows})

    for (backend, driver, mode, m), group in sorted(cells.items()):
        n_vals = sorted({row["n"] for row in group})
        k_vals = sorted({row["k"] for row in group})
        if len(n_vals) < 2 or len(k_vals) < 2:
            print(f"[i] skipped 3D surface for {backend} {driver} {mode} M={m} (need >=2 N and >=2 K values)")
            continue
        latency = np.full((len(k_vals), len(n_vals)), np.nan)
        n_index = {v: i for i, v in enumerate(n_vals)}
        k_index = {v: i for i, v in enumerate(k_vals)}
        for n in n_vals:
            for k in k_vals:
                values = [r["latency_us"] for r in group if r["n"] == n and r["k"] == k]
                if values:
                    latency[k_index[k], n_index[n]] = min(values)
        gflops = np.full_like(latency, np.nan)
        for i, k in enumerate(k_vals):
            for j, n in enumerate(n_vals):
                us = latency[i, j]
                if np.isfinite(us) and us > 0:
                    gflops[i, j] = 2.0 * m * n * k / us / 1e3
        X, Y = np.meshgrid(n_vals, k_vals)

        fig = plt.figure(figsize=(12, 4.8))
        for panel, (z, zlabel, cmap) in enumerate(
            ((gflops, "GFLOPS", "viridis"), (latency, "latency (us)", "magma")), start=1
        ):
            ax = fig.add_subplot(1, 2, panel, projection="3d")
            ax.plot_surface(X, Y, z, cmap=cmap, linewidth=0, antialiased=True)
            ax.set_xlabel("N")
            ax.set_ylabel("K")
            ax.set_zlabel(zlabel)
            ax.set_xlim(min(all_n), max(all_n))
            ax.set_ylim(min(all_k), max(all_k))
            ax.set_title(f"M={m} {zlabel}")
        fig.suptitle(f"{backend} driver={driver} mode={mode} M={m} (min latency, clocks: {label})")
        fig.tight_layout()
        name = f"sweep_{backend}_{driver}_{mode}_m{m}.png".replace("/", "_").replace(" ", "_")
        path = os.path.join(args.output, name)
        fig.savefig(path, dpi=120)
        plt.close(fig)
        print(f"[ok] {path}")

    plot_intensity(rows, args.output, clocks)
    plot_comparison(rows, args.output, clocks)


if __name__ == "__main__":
    main()
