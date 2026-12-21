#!/usr/bin/env python3
"""Fit a Markov length from one or more coupled flagged-dephasing CMI scans."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scans", type=Path, nargs="+", help="NPZ files from scan_flagged_cmi_coupled.py")
    parser.add_argument("--fit-min-ring-l", type=int, default=1)
    parser.add_argument("--fit-max-ring-l", type=int)
    parser.add_argument("--csv", type=Path, default=Path("data/flagged_markov_length.csv"))
    parser.add_argument("--plot", type=Path, help="optional path for the semilog CMI plot")
    args = parser.parse_args()

    if args.fit_min_ring_l < 0:
        parser.error("--fit-min-ring-l must be nonnegative")
    if args.fit_max_ring_l is not None and args.fit_max_ring_l < args.fit_min_ring_l:
        parser.error("--fit-max-ring-l must be at least --fit-min-ring-l")

    fig, ax = None, None
    if args.plot is not None:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)

    rows = []
    geometry = None
    seen_rates = set()
    for path in args.scans:
        with np.load(path, allow_pickle=False) as data:
            scan_geometry = (int(data["lx"]), int(data["ly"]), int(data["q"]))
            ring_l = data["ring_l"]
            p_values = data["p_values"]
            cmi_values = data["total_mean"]
            cmi_errors = data["total_stderr"]

        if geometry is None:
            geometry = scan_geometry
        if scan_geometry != geometry:
            parser.error(f"{path} has a different lattice size or flux")
        if len(np.unique(ring_l)) != len(ring_l):
            parser.error(f"{path} contains duplicate buffer thicknesses")

        order = np.argsort(ring_l)
        ell = ring_l[order]
        in_window = ell >= args.fit_min_ring_l
        if args.fit_max_ring_l is not None:
            in_window &= ell <= args.fit_max_ring_l

        for p, means, errors in zip(p_values, cmi_values, cmi_errors, strict=True):
            if p in seen_rates:
                parser.error(f"measurement rate {p:g} appears more than once")
            seen_rates.add(p)
            cmi = means[order]
            positive = np.isfinite(cmi) & (cmi > 0)
            selected = positive & in_window
            fit_ell = ell[selected]

            slope = log_prefactor = xi = np.nan
            if fit_ell.size >= 2:
                log_cmi = np.log(cmi[selected])
                slope, offset = np.polyfit(fit_ell, log_cmi - log_cmi[0], deg=1)
                log_prefactor = offset + log_cmi[0]
                if slope < 0:
                    xi = -1.0 / slope

            first_ell = int(fit_ell[0]) if fit_ell.size else None
            last_ell = int(fit_ell[-1]) if fit_ell.size else None
            rows.append((p, first_ell, last_ell, fit_ell.size, slope, log_prefactor, xi))
            print(f"p={p:g}  xi={xi:.8g}  slope={slope:.8g}  nfit={fit_ell.size}")

            if ax is not None and np.any(positive):
                points = ax.errorbar(
                    ell[positive],
                    cmi[positive],
                    yerr=errors[order][positive],
                    marker="o",
                    capsize=3,
                    label=f"p={p:g}",
                )
                if np.isfinite(xi):
                    ax.plot(
                        fit_ell,
                        np.exp(log_prefactor + slope * fit_ell),
                        "--",
                        color=points.lines[0].get_color(),
                    )

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["p", "fit_min_ring_l", "fit_max_ring_l", "nfit", "slope", "log_prefactor", "xi"])
        writer.writerows(sorted(rows))
    print(f"saved fits to {args.csv}")

    if ax is not None:
        ax.set_yscale("log")
        ax.set_xlabel(r"Buffer thickness $\ell$")
        ax.set_ylabel(r"$I(A:C\mid B)$ (nats)")
        ax.grid(alpha=0.25)
        if ax.has_data():
            ax.legend()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=180)
        plt.close(fig)
        print(f"saved plot to {args.plot}")


if __name__ == "__main__":
    main()
