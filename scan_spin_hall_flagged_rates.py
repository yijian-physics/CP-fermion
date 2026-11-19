#!/usr/bin/env python3
"""Sweep the flagged spin-Hall estimator over measurement rates.

By default this runs p = 0.1, 0.2, ..., 0.9 with 2400 samples per point, while
keeping the other `sample_spin_hall_flagged.py` parameters at their defaults.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from sample_flagged_dephasing import fast_measure_site_orbitals, reference_measure_site_orbitals
from sample_spin_hall_flagged import (
    ensure_parent_dir,
    estimate_spin_hall,
    gauge_free_measure_site_orbitals,
    half_cylinder_sites,
)
from verify_higher_hall_orbitals import hofstadter_open_cylinder_boundary_ap
from verify_single_copy import occupied_orbitals


def default_rates() -> np.ndarray:
    return np.arange(1, 10, dtype=np.float64) / 10.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lx", type=int, default=20)
    parser.add_argument("--ly", type=int, default=45)
    parser.add_argument("--q", type=int, default=5)
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--filled-bands", type=int, default=1)
    parser.add_argument("--charge-p-first", type=int, default=1)
    parser.add_argument("--charge-p-second", type=int, default=3)
    parser.add_argument("--nsample", type=int, default=2400)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cut-x", type=int, default=0, help="default 0 means lx//2")
    parser.add_argument("--tol", type=float, default=1e-12)
    parser.add_argument(
        "--measurement-update",
        choices=("gauge-free", "fast", "reference"),
        default="gauge-free",
    )
    parser.add_argument(
        "--save",
        default="data/spin_hall_flagged_rate_scan_p010_p090_N2400.npz",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.lx % 10 != 0:
        raise ValueError("For this spin-Hall check, choose Lx a multiple of 10.")
    if args.ly % 15 != 0:
        raise ValueError("For this spin-Hall check, choose Ly a multiple of 15.")
    if not (0 < args.cut_x < args.lx):
        raise ValueError("--cut-x must lie between 1 and lx-1.")
    if args.ly % args.n != 0:
        raise ValueError("Ly must be divisible by n.")
    if args.nsample < 1:
        raise ValueError("--nsample must be positive.")

    nsites = args.lx * args.ly
    if nsites % args.q != 0:
        raise ValueError("Choose lx * ly divisible by q.")
    if not (1 <= args.filled_bands < args.q):
        raise ValueError("--filled-bands must be between 1 and q-1.")


def measurement_update_from_name(name: str):
    if name == "gauge-free":
        return gauge_free_measure_site_orbitals
    if name == "fast":
        return fast_measure_site_orbitals
    if name == "reference":
        return reference_measure_site_orbitals
    raise ValueError(f"Unknown measurement update: {name}")


def main() -> None:
    args = parse_args()
    args.cut_x = args.cut_x if args.cut_x > 0 else args.lx // 2
    validate_args(args)

    rates = default_rates()
    measurement_update = measurement_update_from_name(args.measurement_update)

    start_total = time.perf_counter()
    start_diag = time.perf_counter()
    hamiltonian = hofstadter_open_cylinder_boundary_ap(args.lx, args.ly, args.q)
    nsites = args.lx * args.ly
    nocc = args.filled_bands * nsites // args.q
    evals, q0 = occupied_orbitals(hamiltonian, nocc)
    diag_time = time.perf_counter() - start_diag
    gap = float(evals[nocc] - evals[nocc - 1])

    estimates = np.empty(len(rates), dtype=np.complex128)
    stderr_complex = np.empty(len(rates), dtype=np.complex128)
    phases = np.empty(len(rates), dtype=np.float64)
    phase_stderr = np.empty(len(rates), dtype=np.float64)
    amplitudes = np.empty(len(rates), dtype=np.float64)
    mean_measured_a = np.empty(len(rates), dtype=np.float64)
    mean_measured_b = np.empty(len(rates), dtype=np.float64)
    mean_sqrt_ratio = np.empty(len(rates), dtype=np.float64)
    std_sqrt_ratio = np.empty(len(rates), dtype=np.float64)
    sample_time = np.empty(len(rates), dtype=np.float64)
    total_time = np.empty(len(rates), dtype=np.float64)

    samples = np.empty((len(rates), args.nsample), dtype=np.complex128)
    sqrt_ratios = np.empty((len(rates), args.nsample), dtype=np.float64)
    measured_a = np.empty((len(rates), args.nsample), dtype=np.int64)
    measured_b = np.empty((len(rates), args.nsample), dtype=np.int64)

    print("Flagged spin-Hall measurement-rate scan")
    print(
        f"flux=+2*pi/{args.q}, lattice={args.lx}x{args.ly}, cut_x={args.cut_x}, "
        f"nocc={nocc}, nsample={args.nsample}, update={args.measurement_update}"
    )
    print(f"single-particle gap = {gap: .6e}")
    print()

    for rate_index, measurement_rate in enumerate(rates):
        estimate, arrays = estimate_spin_hall(
            q0,
            args.lx,
            args.ly,
            args.n,
            args.cut_x,
            args.charge_p_first,
            args.charge_p_second,
            float(measurement_rate),
            args.nsample,
            args.seed,
            args.tol,
            measurement_update,
            diag_time,
        )

        estimates[rate_index] = estimate.value
        stderr_complex[rate_index] = estimate.stderr_complex
        phases[rate_index] = estimate.phase
        phase_stderr[rate_index] = estimate.phase_stderr
        amplitudes[rate_index] = estimate.amplitude
        mean_measured_a[rate_index] = estimate.mean_measured_a
        mean_measured_b[rate_index] = estimate.mean_measured_b
        mean_sqrt_ratio[rate_index] = estimate.mean_sqrt_ratio
        std_sqrt_ratio[rate_index] = estimate.std_sqrt_ratio
        sample_time[rate_index] = estimate.sample_time
        total_time[rate_index] = estimate.total_time

        samples[rate_index, :] = arrays["samples"]
        sqrt_ratios[rate_index, :] = arrays["sqrt_ratios"]
        measured_a[rate_index, :] = arrays["measured_a"]
        measured_b[rate_index, :] = arrays["measured_b"]

        print(
            f"p={measurement_rate:.1f}  "
            f"T={estimate.value.real: .10e}{estimate.value.imag:+.10e}j  "
            f"arg={estimate.phase: .10f} +/- {estimate.phase_stderr:.3e}  "
            f"|T|={estimate.amplitude: .10e}  "
            f"time={estimate.sample_time:.3f}s"
        )

    predicted_phase_plus = 2.0 * np.pi / 3.0
    predicted_phase_note = -2.0 * np.pi / 3.0
    c_from_plus_convention = phases / predicted_phase_plus
    c_from_note_convention = phases / predicted_phase_note
    total_wall_time = time.perf_counter() - start_total

    if args.save.lower() != "none":
        ensure_parent_dir(args.save)
        a_sites, b_sites = half_cylinder_sites(args.lx, args.ly, args.cut_x)
        np.savez(
            args.save,
            measurement_rates=rates,
            estimates=estimates,
            stderr_complex=stderr_complex,
            phases=phases,
            phase_stderr=phase_stderr,
            amplitudes=amplitudes,
            c_from_plus_convention=c_from_plus_convention,
            c_from_note_convention=c_from_note_convention,
            mean_measured_a=mean_measured_a,
            mean_measured_b=mean_measured_b,
            mean_sqrt_ratio=mean_sqrt_ratio,
            std_sqrt_ratio=std_sqrt_ratio,
            samples=samples,
            sqrt_ratios=sqrt_ratios,
            measured_a=measured_a,
            measured_b=measured_b,
            lx=args.lx,
            ly=args.ly,
            q=args.q,
            n=args.n,
            filled_bands=args.filled_bands,
            nocc=nocc,
            cut_x=args.cut_x,
            charge_p_first=args.charge_p_first,
            charge_p_second=args.charge_p_second,
            nsample=args.nsample,
            seed=args.seed,
            measurement_update=args.measurement_update,
            gap=gap,
            sites_a_count=len(a_sites),
            sites_b_count=len(b_sites),
            diag_time=diag_time,
            sample_time=sample_time,
            total_time=total_time,
            total_wall_time=total_wall_time,
        )
        print()
        print(f"saved arrays to {args.save}")
    print(f"total wall time = {total_wall_time:.3f} s")


if __name__ == "__main__":
    main()
