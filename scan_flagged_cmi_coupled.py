#!/usr/bin/env python3
"""Scan coupled flagged-dephasing CMI versus measurement rate and B thickness."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from estimate_flagged_cmi import direct_gaussian_entropy, make_regions
from estimate_flagged_cmi_coupled import (
    replay_record_on_region,
    sample_record_on_region,
    stderr,
)
from verify_single_copy import band_gap_report, hofstadter_hamiltonian, occupied_orbitals


def parse_int_range(text: str) -> list[int]:
    if ":" in text:
        pieces = [int(piece) for piece in text.split(":")]
        if len(pieces) == 2:
            start, stop = pieces
            step = 1
        elif len(pieces) == 3:
            start, stop, step = pieces
        else:
            raise ValueError("Range format must be start:stop or start:stop:step.")
        if step < 1:
            raise ValueError("Range step must be positive.")
        return list(range(start, stop + 1, step))
    return [int(piece) for piece in text.split(",") if piece.strip()]


def parse_float_range(text: str) -> list[float]:
    if ":" in text:
        pieces = [float(piece) for piece in text.split(":")]
        if len(pieces) != 3:
            raise ValueError("Float range format must be start:stop:step.")
        start, stop, step = pieces
        if step <= 0.0:
            raise ValueError("Float range step must be positive.")
        count = int(round((stop - start) / step)) + 1
        return [round(start + step * idx, 12) for idx in range(count)]
    return [float(piece) for piece in text.split(",") if piece.strip()]


def ensure_parent(path: str) -> None:
    parent = Path(path).expanduser().parent
    if str(parent) not in ("", "."):
        parent.mkdir(parents=True, exist_ok=True)


def point_seed(base_seed: int, p: float, ring_l: int) -> int:
    p_key = int(round(1000.0 * p))
    return int((base_seed + 1_000_003 * p_key + 9_176 * ring_l) % (2**32))


def estimate_coupled_cmi_ring_scan(
    q0: np.ndarray,
    regions_by_l: dict[int, object],
    ring_l_values: np.ndarray,
    measurement_rate: float,
    nsample: int,
    rng: np.random.Generator,
    tol: float,
) -> dict[str, np.ndarray]:
    """Estimate all ring_l values while reusing each sampled ABC record."""
    nsites = q0.shape[0]
    nrings = len(ring_l_values)
    classical_samples = np.empty((nrings, nsample), dtype=np.float64)
    quantum_samples = np.empty((nrings, nsample), dtype=np.float64)
    total_samples = np.empty((nrings, nsample), dtype=np.float64)
    measured_counts = np.empty(nsample, dtype=np.int64)

    abc_region = regions_by_l[int(ring_l_values[0])].abc
    for sample_index in range(nsample):
        record, abc = sample_record_on_region(
            q0,
            abc_region,
            nsites,
            measurement_rate,
            rng,
            tol,
        )
        measured_counts[sample_index] = abc.measured_count

        for ring_index, ring_l in enumerate(ring_l_values):
            regions = regions_by_l[int(ring_l)]
            ab = replay_record_on_region(q0, regions.ab, record, measurement_rate, tol)
            bc = replay_record_on_region(q0, regions.bc, record, measurement_rate, tol)
            b = replay_record_on_region(q0, regions.b, record, measurement_rate, tol)

            classical = (
                abc.log_probability
                + b.log_probability
                - ab.log_probability
                - bc.log_probability
            )
            quantum = (
                ab.quantum_entropy
                + bc.quantum_entropy
                - b.quantum_entropy
                - abc.quantum_entropy
            )
            classical_samples[ring_index, sample_index] = classical
            quantum_samples[ring_index, sample_index] = quantum
            total_samples[ring_index, sample_index] = classical + quantum

    return {
        "classical_mean": np.mean(classical_samples, axis=1),
        "classical_stderr": np.array([stderr(samples) for samples in classical_samples]),
        "quantum_mean": np.mean(quantum_samples, axis=1),
        "quantum_stderr": np.array([stderr(samples) for samples in quantum_samples]),
        "total_mean": np.mean(total_samples, axis=1),
        "total_stderr": np.array([stderr(samples) for samples in total_samples]),
        "mean_measured": np.full(nrings, float(np.mean(measured_counts))),
    }


def write_csv(
    path: str,
    p_values: np.ndarray,
    ring_l_values: np.ndarray,
    seeds: np.ndarray,
    b_size: np.ndarray,
    direct_cmi_p0: np.ndarray,
    classical_mean: np.ndarray,
    classical_stderr: np.ndarray,
    quantum_mean: np.ndarray,
    quantum_stderr: np.ndarray,
    total_mean: np.ndarray,
    total_stderr: np.ndarray,
    mean_measured: np.ndarray,
    point_time: np.ndarray,
) -> None:
    ensure_parent(path)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "p",
                "ring_l",
                "AB_side",
                "B_size",
                "seed",
                "direct_cmi_p0",
                "classical_mean",
                "classical_stderr",
                "quantum_mean",
                "quantum_stderr",
                "total_mean",
                "total_stderr",
                "mean_measured",
                "time_seconds",
            ]
        )
        for p_index, p in enumerate(p_values):
            for ring_index, ring_l in enumerate(ring_l_values):
                writer.writerow(
                    [
                        f"{p:.12g}",
                        int(ring_l),
                        int(2 * ring_l + 2),
                        int(b_size[ring_index]),
                        int(seeds[p_index, ring_index]),
                        f"{direct_cmi_p0[ring_index]:.16e}",
                        f"{classical_mean[p_index, ring_index]:.16e}",
                        f"{classical_stderr[p_index, ring_index]:.16e}",
                        f"{quantum_mean[p_index, ring_index]:.16e}",
                        f"{quantum_stderr[p_index, ring_index]:.16e}",
                        f"{total_mean[p_index, ring_index]:.16e}",
                        f"{total_stderr[p_index, ring_index]:.16e}",
                        f"{mean_measured[p_index, ring_index]:.16e}",
                        f"{point_time[p_index, ring_index]:.6f}",
                    ]
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lx", type=int, default=24)
    parser.add_argument("--ly", type=int, default=24)
    parser.add_argument("--q", type=int, default=4, help="flux denominator: flux=2*pi/q")
    parser.add_argument("--p-values", default="0.1:0.9:0.1")
    parser.add_argument("--ring-l", default="1:7", help="B thickness values, e.g. 1:7 or 1,2,3")
    parser.add_argument("--nsample", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--tol", type=float, default=1e-12)
    parser.add_argument("--save", default="data/coupled_flagged_cmi_p_l_scan.npz")
    parser.add_argument("--csv", default="data/coupled_flagged_cmi_p_l_scan.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    p_values = np.array(parse_float_range(args.p_values), dtype=np.float64)
    ring_l_values = np.array(parse_int_range(args.ring_l), dtype=np.int64)

    if args.nsample < 1:
        raise ValueError("--nsample must be positive.")
    if np.any((p_values < 0.0) | (p_values > 1.0)):
        raise ValueError("All p values must lie in [0, 1].")
    if np.any(ring_l_values < 0):
        raise ValueError("All ring_l values must be nonnegative.")
    if np.max(2 * ring_l_values + 2) > min(args.lx, args.ly):
        raise ValueError("Need 2*ring_l+2 <= min(lx, ly).")

    nsites = args.lx * args.ly
    if nsites % args.q != 0:
        raise ValueError("Choose lx * ly divisible by q.")
    if args.lx % args.q != 0:
        raise ValueError("Default square torus in this gauge needs lx divisible by q.")

    start_total = time.perf_counter()
    flux = 2.0 * np.pi / args.q
    nocc = nsites // args.q
    hamiltonian = hofstadter_hamiltonian(args.lx, args.ly, flux, pbc_x=True)
    evals, q0 = occupied_orbitals(hamiltonian, nocc)

    shape = (len(p_values), len(ring_l_values))
    seeds = np.empty(shape, dtype=np.uint32)
    classical_mean = np.empty(shape, dtype=np.float64)
    classical_stderr = np.empty(shape, dtype=np.float64)
    quantum_mean = np.empty(shape, dtype=np.float64)
    quantum_stderr = np.empty(shape, dtype=np.float64)
    total_mean = np.empty(shape, dtype=np.float64)
    total_stderr = np.empty(shape, dtype=np.float64)
    mean_measured = np.empty(shape, dtype=np.float64)
    point_time = np.empty(shape, dtype=np.float64)
    direct_cmi_p0 = np.empty(len(ring_l_values), dtype=np.float64)
    b_size = np.empty(len(ring_l_values), dtype=np.int64)

    print("Coupled flagged-dephasing CMI p/l scan")
    print(f"flux = 2*pi/{args.q}, lattice = {args.lx} x {args.ly}, nocc = {nocc}")
    print(f"nsample per point = {args.nsample}, base seed = {args.seed}")
    print("p values =", ", ".join(f"{p:.1f}" for p in p_values))
    print("ring_l values =", ", ".join(str(int(ring_l)) for ring_l in ring_l_values))
    print(band_gap_report(evals, nocc))
    print()

    regions_by_l = {}
    for ring_index, ring_l in enumerate(ring_l_values):
        regions = make_regions(args.lx, args.ly, int(ring_l))
        regions_by_l[int(ring_l)] = regions
        b_size[ring_index] = len(regions.b)
        direct_entropies = {
            "B": direct_gaussian_entropy(q0, regions.b, args.tol),
            "AB": direct_gaussian_entropy(q0, regions.ab, args.tol),
            "BC": direct_gaussian_entropy(q0, regions.bc, args.tol),
            "ABC": direct_gaussian_entropy(q0, regions.abc, args.tol),
        }
        direct_cmi_p0[ring_index] = (
            direct_entropies["AB"]
            + direct_entropies["BC"]
            - direct_entropies["B"]
            - direct_entropies["ABC"]
        )

    for p_index, p in enumerate(p_values):
        print(f"p = {p:.1f}")
        seed = point_seed(args.seed, float(p), 0)
        rng = np.random.default_rng(seed)
        start_p = time.perf_counter()
        estimates = estimate_coupled_cmi_ring_scan(
            q0,
            regions_by_l,
            ring_l_values,
            float(p),
            args.nsample,
            rng,
            args.tol,
        )
        elapsed_p = time.perf_counter() - start_p

        for ring_index, ring_l in enumerate(ring_l_values):
            seeds[p_index, ring_index] = seed
            classical_mean[p_index, ring_index] = estimates["classical_mean"][ring_index]
            classical_stderr[p_index, ring_index] = estimates["classical_stderr"][ring_index]
            quantum_mean[p_index, ring_index] = estimates["quantum_mean"][ring_index]
            quantum_stderr[p_index, ring_index] = estimates["quantum_stderr"][ring_index]
            total_mean[p_index, ring_index] = estimates["total_mean"][ring_index]
            total_stderr[p_index, ring_index] = estimates["total_stderr"][ring_index]
            mean_measured[p_index, ring_index] = estimates["mean_measured"][ring_index]
            point_time[p_index, ring_index] = elapsed_p

            print(
                f"  l={ring_l:2d}, |B|={b_size[ring_index]:3d}, "
                f"I={total_mean[p_index, ring_index]: .8e} "
                f"+/- {total_stderr[p_index, ring_index]:.2e}, "
                f"class={classical_mean[p_index, ring_index]: .3e}, "
                f"quant={quantum_mean[p_index, ring_index]: .8e}, "
                f"p-time={elapsed_p: .1f}s"
            )
        print()

    ensure_parent(args.save)
    np.savez(
        args.save,
        lx=args.lx,
        ly=args.ly,
        q=args.q,
        nsample=args.nsample,
        base_seed=args.seed,
        p_values=p_values,
        ring_l=ring_l_values,
        ab_side=2 * ring_l_values + 2,
        b_size=b_size,
        seeds=seeds,
        direct_cmi_p0=direct_cmi_p0,
        classical_mean=classical_mean,
        classical_stderr=classical_stderr,
        quantum_mean=quantum_mean,
        quantum_stderr=quantum_stderr,
        total_mean=total_mean,
        total_stderr=total_stderr,
        mean_measured=mean_measured,
        point_time=point_time,
    )
    write_csv(
        args.csv,
        p_values,
        ring_l_values,
        seeds,
        b_size,
        direct_cmi_p0,
        classical_mean,
        classical_stderr,
        quantum_mean,
        quantum_stderr,
        total_mean,
        total_stderr,
        mean_measured,
        point_time,
    )

    elapsed_total = time.perf_counter() - start_total
    print(f"saved data to {args.save}")
    print(f"saved CSV to  {args.csv}")
    print(f"elapsed time = {elapsed_total: .3f} s")


if __name__ == "__main__":
    main()
