#!/usr/bin/env python3
"""Monte Carlo estimator for the flagged-dephasing diagnostic.

This samples the measurement-record expansion discussed in the notes.  For
each trajectory m, it builds the post-measurement Slater state |psi_m>, builds
the flag-swapped trajectory S_F m and its state |psi_{S m}>, and estimates

    sum_m sqrt(p_m p_{S m}) <psi_m|U(phi)|psi_{S m}>
        <psi_m^*|S|psi_{S m}^*>

by sampling m from p_m.  The post-measurement orbital phases are fixed
sequentially by requiring det(Q_child^dag Q_parent) = sqrt(p_outcome) > 0.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from verify_single_copy import (
    Regions,
    band_gap_report,
    hofstadter_hamiltonian,
    make_strip_regions,
    occupied_orbitals,
    swap_permutation,
    winding,
)

MeasurementUpdate = Callable[[np.ndarray, int, int, float], tuple[np.ndarray, float]]


@dataclass
class Trajectory:
    record: np.ndarray
    orbitals: np.ndarray
    born_probability: float


@dataclass
class PairedTrajectories:
    record: np.ndarray
    orbitals: np.ndarray
    born_probability: float
    swapped_record: np.ndarray
    swapped_orbitals: np.ndarray
    swapped_born_probability: float


def slater_overlap_u(q_left: np.ndarray, q_right_u: np.ndarray) -> complex:
    sign, logabs = np.linalg.slogdet(q_left.conjugate().T @ q_right_u)
    return sign * np.exp(logabs)


def slater_overlap(q_left: np.ndarray, q_right: np.ndarray) -> complex:
    return slater_overlap_u(q_left, q_right)


def fix_positive_parent_overlap(
    q_child: np.ndarray,
    overlap_with_parent: complex,
    expected: float,
    tol: float,
) -> np.ndarray:
    """Set the child Slater phase using a known parent-child overlap.

    `overlap_with_parent` is det(Q_child^dag Q_parent) before the phase fix.
    Multiplying one child orbital by z / |z| makes the determinant real
    positive, because the overlap uses Q_child^dag.
    """
    z = overlap_with_parent
    if abs(z) < tol:
        raise ValueError("Cannot phase-fix a child state with zero parent overlap.")
    if abs(abs(z) - expected) > 1000.0 * tol:
        raise RuntimeError(
            f"unexpected parent-child overlap magnitude {abs(z)}, expected {expected}"
        )
    q_fixed = q_child.copy()
    q_fixed[:, 0] *= z / abs(z)
    return q_fixed


def nullspace_of_row(row: np.ndarray, tol: float) -> tuple[np.ndarray, complex]:
    u_svd, singular_values, vh = np.linalg.svd(row[None, :], full_matrices=True)
    if singular_values[0] < tol:
        raise ValueError("The occupied outcome has zero probability.")
    basis = vh[1:, :].conjugate().T

    # For Q_child = [|i>, Q B],
    # det(Q_child^dag Q_parent) = det([row; B^dag]).
    # With row = u * s * vh[0, :], B^dag = vh[1:, :], so this determinant is
    # u * s * det(vh).
    overlap_with_parent = u_svd[0, 0] * singular_values[0] * np.linalg.det(vh)
    return basis, overlap_with_parent


def reference_measure_site_orbitals(
    q_parent: np.ndarray,
    measured_site: int,
    outcome: int,
    tol: float,
) -> tuple[np.ndarray, float]:
    nsites, nocc = q_parent.shape
    row = q_parent[measured_site, :]
    p_occ = float(np.vdot(row, row).real)
    p_occ = min(max(p_occ, 0.0), 1.0)

    if outcome == 1:
        probability = p_occ
        if probability < tol:
            raise ValueError(f"Outcome n_{measured_site}=1 has probability {probability}.")
        basis, overlap_with_parent = nullspace_of_row(row, tol)
        q_child = np.zeros_like(q_parent)
        q_child[measured_site, 0] = 1.0
        q_child[:, 1:] = q_parent @ basis
    elif outcome == 2:
        probability = 1.0 - p_occ
        if probability < tol:
            raise ValueError(f"Outcome n_{measured_site}=0 has probability {probability}.")
        projected = q_parent.copy()
        projected[measured_site, :] = 0.0
        q_child, r_factor = np.linalg.qr(projected, mode="reduced")
        if q_child.shape != (nsites, nocc):
            raise RuntimeError("QR returned an unexpected orbital-frame shape.")
        overlap_with_parent = np.prod(np.diag(r_factor))
    else:
        raise ValueError("Measured outcome must be 1=occupied or 2=empty.")

    q_child = fix_positive_parent_overlap(q_child, overlap_with_parent, np.sqrt(probability), tol)
    return q_child, probability


def fix_positive_parent_overlap_from_frames(
    q_child: np.ndarray,
    q_parent: np.ndarray,
    expected: float,
    tol: float,
) -> np.ndarray:
    z = slater_overlap(q_child, q_parent)
    return fix_positive_parent_overlap(q_child, z, expected, tol)


def householder_nullspace(row: np.ndarray, tol: float) -> np.ndarray:
    """Return B with row @ B = 0 and B^dag B = I using one Householder reflector."""
    norm = np.linalg.norm(row)
    if norm < tol:
        raise ValueError("Cannot build occupied nullspace for zero row.")

    x = row.conjugate() / norm
    phase = 1.0 + 0.0j if abs(x[0]) < tol else x[0] / abs(x[0])
    alpha = -phase

    vector = x.copy()
    vector[0] -= alpha
    vector_norm_sq = float(np.vdot(vector, vector).real)
    if vector_norm_sq < tol:
        householder = np.eye(len(row), dtype=np.complex128)
    else:
        householder = np.eye(len(row), dtype=np.complex128)
        householder -= 2.0 * np.outer(vector, vector.conjugate()) / vector_norm_sq

    # H x = alpha e_1, so row @ H has zero entries from column 1 onward.
    return householder[:, 1:]


def fast_measure_site_orbitals(
    q_parent: np.ndarray,
    measured_site: int,
    outcome: int,
    tol: float,
) -> tuple[np.ndarray, float]:
    """Projectively measure n_i using rank-one and Householder updates.

    For n_i=0 this avoids a tall QR by applying
    (I - row^dag row)^(-1/2).  For n_i=1 it avoids a row SVD by using a
    Householder nullspace basis.  The same positive parent-overlap phase
    convention is used as in `reference_measure_site_orbitals`.
    """
    nsites, nocc = q_parent.shape
    row = q_parent[measured_site, :]
    p_occ = float(np.vdot(row, row).real)
    p_occ = min(max(p_occ, 0.0), 1.0)

    if outcome == 1:
        probability = p_occ
        if probability < tol:
            raise ValueError(f"Outcome n_{measured_site}=1 has probability {probability}.")

        basis = householder_nullspace(row, tol)
        q_child = np.zeros_like(q_parent)
        q_child[measured_site, 0] = 1.0
        q_child[:, 1:] = q_parent @ basis
        q_child = fix_positive_parent_overlap_from_frames(
            q_child,
            q_parent,
            expected=np.sqrt(probability),
            tol=tol,
        )

    elif outcome == 2:
        probability = 1.0 - p_occ
        if probability < tol:
            raise ValueError(f"Outcome n_{measured_site}=0 has probability {probability}.")

        projected = q_parent.copy()
        projected[measured_site, :] = 0.0

        if p_occ < tol:
            q_child = projected
        else:
            alpha = (1.0 / np.sqrt(probability) - 1.0) / p_occ
            projected_row_dual = projected @ row.conjugate()
            q_child = projected + alpha * projected_row_dual[:, None] * row[None, :]

        if q_child.shape != (nsites, nocc):
            raise RuntimeError("Rank-one update returned an unexpected orbital-frame shape.")

    else:
        raise ValueError("Measured outcome must be 1=occupied or 2=empty.")

    return q_child, probability


# Backward-compatible name for scripts that imported the old QR/SVD update.
measure_site_orbitals = reference_measure_site_orbitals


def sample_trajectory(
    q0: np.ndarray,
    measurement_rate: float,
    rng: np.random.Generator,
    tol: float,
    measurement_update: MeasurementUpdate,
) -> Trajectory:
    nsites = q0.shape[0]
    record = np.zeros(nsites, dtype=np.int8)
    q = q0.copy()
    born_probability = 1.0

    for measured_site in range(nsites):
        if rng.random() >= measurement_rate:
            continue
        p_occ = float(np.vdot(q[measured_site, :], q[measured_site, :]).real)
        outcome = 1 if rng.random() < p_occ else 2
        q, conditional_probability = measurement_update(q, measured_site, outcome, tol)
        record[measured_site] = outcome
        born_probability *= conditional_probability

    return Trajectory(record=record, orbitals=q, born_probability=born_probability)


def generate_record(nsites: int, measurement_rate: float, rng: np.random.Generator) -> np.ndarray:
    should_measure = rng.random(nsites) < measurement_rate
    # Temporary outcomes are sampled later from the Born probabilities.
    record = np.zeros(nsites, dtype=np.int8)
    record[should_measure] = -1
    return record


def apply_measurement_subset(
    q_start: np.ndarray,
    record: np.ndarray,
    sites: np.ndarray,
    rng: np.random.Generator | None,
    tol: float,
    measurement_update: MeasurementUpdate,
) -> tuple[np.ndarray, float]:
    q = q_start.copy()
    born_probability = 1.0

    for measured_site in sites:
        outcome = int(record[int(measured_site)])
        if outcome == 0:
            continue
        if outcome == -1:
            if rng is None:
                raise ValueError("Cannot sample an unset measurement outcome without rng.")
            p_occ = float(np.vdot(q[int(measured_site), :], q[int(measured_site), :]).real)
            outcome = 1 if rng.random() < p_occ else 2
            record[int(measured_site)] = outcome
        q, conditional_probability = measurement_update(
            q,
            int(measured_site),
            outcome,
            tol,
        )
        born_probability *= conditional_probability

    return q, born_probability


def sample_paired_trajectories_shared(
    q0: np.ndarray,
    regions: Regions,
    measurement_rate: float,
    rng: np.random.Generator,
    tol: float,
    measurement_update: MeasurementUpdate,
) -> PairedTrajectories:
    nsites = q0.shape[0]
    record = generate_record(nsites, measurement_rate, rng)

    swapped_region = np.zeros(nsites, dtype=bool)
    swapped_region[regions.r1] = True
    swapped_region[regions.r3] = True
    outside_sites = np.flatnonzero(~swapped_region)
    inside_sites = np.flatnonzero(swapped_region)

    q_shared, prob_shared = apply_measurement_subset(
        q0,
        record,
        outside_sites,
        rng,
        tol,
        measurement_update,
    )

    q_original, prob_original_inside = apply_measurement_subset(
        q_shared,
        record,
        inside_sites,
        rng,
        tol,
        measurement_update,
    )
    record_s = swapped_record(record, regions)
    q_swapped, prob_swapped_inside = apply_measurement_subset(
        q_shared,
        record_s,
        inside_sites,
        None,
        tol,
        measurement_update,
    )

    return PairedTrajectories(
        record=record.copy(),
        orbitals=q_original,
        born_probability=prob_shared * prob_original_inside,
        swapped_record=record_s,
        swapped_orbitals=q_swapped,
        swapped_born_probability=prob_shared * prob_swapped_inside,
    )


def trajectory_from_record(
    q0: np.ndarray,
    record: np.ndarray,
    tol: float,
    measurement_update: MeasurementUpdate,
) -> Trajectory:
    q = q0.copy()
    born_probability = 1.0
    for measured_site, outcome in enumerate(record):
        if outcome == 0:
            continue
        q, conditional_probability = measurement_update(q, measured_site, int(outcome), tol)
        born_probability *= conditional_probability
    return Trajectory(record=record.copy(), orbitals=q, born_probability=born_probability)


def swapped_record(record: np.ndarray, regions: Regions) -> np.ndarray:
    swapped = record.copy()
    for a, b in zip(regions.r1, regions.r3):
        swapped[int(a)] = record[int(b)]
        swapped[int(b)] = record[int(a)]
    return swapped


def coords(index: int, ly: int) -> tuple[int, int]:
    return divmod(index, ly)


def apply_diagnostic_u(
    q_right: np.ndarray,
    lx: int,
    ly: int,
    regions: Regions,
    perm: np.ndarray,
    phi: float,
    include_v: bool,
) -> np.ndarray:
    nsites = lx * ly
    right_phase = np.ones(nsites, dtype=np.complex128)
    left_phase = np.ones(nsites, dtype=np.complex128)

    right_phase[regions.r1] *= np.exp(1j * phi)
    left_phase[regions.r1] *= np.exp(-1j * phi)

    if include_v:
        for i in np.concatenate([regions.r1, regions.r2]):
            _, y = coords(int(i), ly)
            right_phase[int(i)] *= np.exp(1j * 2.0 * np.pi * y / ly)

    q_u = right_phase[:, None] * q_right
    q_u = q_u[perm, :]
    q_u = left_phase[:, None] * q_u
    return q_u


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lx", type=int, default=24)
    parser.add_argument("--ly", type=int, default=8)
    parser.add_argument("--q", type=int, default=4, help="flux denominator: flux=2*pi/q")
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--gap", type=int, default=4)
    parser.add_argument("--p", type=float, default=0.1, help="measurement/dephasing rate")
    parser.add_argument("--nsample", type=int, default=100)
    parser.add_argument("--nphi", type=int, default=17)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--open-x", action="store_true")
    parser.add_argument("--tol", type=float, default=1e-12)
    parser.add_argument("--save", default="data/flagged_dephasing_sample.npz")
    parser.add_argument(
        "--measurement-update",
        choices=("fast", "reference"),
        default="fast",
        help="measurement update algorithm; 'reference' keeps the old QR/SVD implementation",
    )
    parser.add_argument(
        "--trajectory-mode",
        choices=("shared", "full"),
        default="shared",
        help="use shared outside-region construction or rebuild both records fully",
    )
    parser.add_argument(
        "--plot",
        default="none",
        help="PNG path for plotting d arg(N/D) / d phi; use 'none' to disable",
    )
    return parser.parse_args()


def phase_derivative(phis: np.ndarray, phase: np.ndarray) -> np.ndarray:
    return np.gradient(phase, phis, edge_order=2)


def save_phase_derivative_plot(
    path: str,
    phis: np.ndarray,
    derivative: np.ndarray,
    winding_value: float,
    p: float,
    nsample: int,
    lx: int,
    ly: int,
    q: int,
) -> None:
    import matplotlib.pyplot as plt

    ensure_parent_dir(path)
    fig, ax = plt.subplots(figsize=(6.0, 4.0), constrained_layout=True)
    ax.plot(phis, derivative, marker="o", markersize=4.0, linewidth=1.3)
    ax.axhline(winding_value, color="black", linestyle="--", linewidth=1.0, alpha=0.6)
    ax.set_xlabel(r"$\phi$")
    ax.set_ylabel(r"$\partial_\phi \arg T(\phi)$")
    ax.set_title(f"flagged p={p}, samples={nsample}, flux=2*pi/{q}, {lx}x{ly}")
    ax.set_xlim(float(phis[0]), float(phis[-1]))
    ax.grid(True, alpha=0.25)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def ensure_parent_dir(path: str) -> None:
    parent = Path(path).expanduser().parent
    if str(parent) not in ("", "."):
        parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    if args.measurement_update == "fast":
        measurement_update = fast_measure_site_orbitals
    else:
        measurement_update = reference_measure_site_orbitals
        print(
            "WARNING: --measurement-update reference uses the old QR/SVD measurement "
            "update and is inefficient. Use the default --measurement-update fast "
            "for production runs."
        )

    nsites = args.lx * args.ly
    if nsites % args.q != 0:
        raise ValueError("Choose lx * ly divisible by q.")
    if (not args.open_x) and (args.lx % args.q != 0):
        raise ValueError("Periodic x in this gauge needs lx divisible by q.")

    start_total = time.perf_counter()
    start_diag = time.perf_counter()
    flux = 2.0 * np.pi / args.q
    nocc = nsites // args.q
    h = hofstadter_hamiltonian(args.lx, args.ly, flux, pbc_x=not args.open_x)
    evals, q0 = occupied_orbitals(h, nocc)
    diag_time = time.perf_counter() - start_diag

    regions = make_strip_regions(args.lx, args.ly, args.width, args.gap)
    perm = swap_permutation(args.lx, args.ly, regions.r1, regions.r3)
    phis = np.linspace(0.0, 2.0 * np.pi, args.nphi)

    numerator = np.zeros(args.nphi, dtype=np.complex128)
    denominator = np.zeros(args.nphi, dtype=np.complex128)
    numerator_samples = np.zeros((args.nsample, args.nphi), dtype=np.complex128)
    denominator_samples = np.zeros((args.nsample, args.nphi), dtype=np.complex128)
    measured_counts = np.empty(args.nsample, dtype=np.int64)
    sqrt_ratios = np.empty(args.nsample, dtype=np.float64)

    start_mc = time.perf_counter()
    for sample_index in range(args.nsample):
        if args.trajectory_mode == "shared":
            paired = sample_paired_trajectories_shared(
                q0,
                regions,
                args.p,
                rng,
                args.tol,
                measurement_update,
            )
            record = paired.record
            q_m = paired.orbitals
            born_probability = paired.born_probability
            q_s = paired.swapped_orbitals
            born_probability_s = paired.swapped_born_probability
        else:
            traj = sample_trajectory(q0, args.p, rng, args.tol, measurement_update)
            record_s = swapped_record(traj.record, regions)
            traj_s = trajectory_from_record(q0, record_s, args.tol, measurement_update)
            record = traj.record
            q_m = traj.orbitals
            born_probability = traj.born_probability
            q_s = traj_s.orbitals
            born_probability_s = traj_s.born_probability

        sqrt_ratio = np.sqrt(born_probability_s / born_probability)
        q_s_for_b = q_s.conjugate()[perm, :]
        b_factor = slater_overlap_u(q_m.conjugate(), q_s_for_b)

        for k, phi in enumerate(phis):
            q_num = apply_diagnostic_u(
                q_s,
                args.lx,
                args.ly,
                regions,
                perm,
                phi,
                include_v=True,
            )
            q_den = apply_diagnostic_u(
                q_s,
                args.lx,
                args.ly,
                regions,
                perm,
                phi,
                include_v=False,
            )
            numerator_samples[sample_index, k] = (
                sqrt_ratio * slater_overlap_u(q_m, q_num) * b_factor
            )
            denominator_samples[sample_index, k] = (
                sqrt_ratio * slater_overlap_u(q_m, q_den) * b_factor
            )

        numerator += numerator_samples[sample_index]
        denominator += denominator_samples[sample_index]

        measured_counts[sample_index] = np.count_nonzero(record)
        sqrt_ratios[sample_index] = sqrt_ratio

    numerator /= args.nsample
    denominator /= args.nsample
    ratio = numerator / denominator
    mc_time = time.perf_counter() - start_mc
    total_time = time.perf_counter() - start_total

    c_num, phase_num = winding(numerator)
    c_den, phase_den = winding(denominator)
    c_ratio, phase_ratio = winding(ratio)
    phase_ratio_derivative = phase_derivative(phis, phase_ratio)
    numerator_std = np.std(numerator_samples, axis=0, ddof=1)
    denominator_std = np.std(denominator_samples, axis=0, ddof=1)
    numerator_stderr = numerator_std / np.sqrt(args.nsample)
    denominator_stderr = denominator_std / np.sqrt(args.nsample)

    print("Flagged-dephasing sampled diagnostic")
    print(f"flux = 2*pi/{args.q}, lattice = {args.lx} x {args.ly}, nocc = {nocc}")
    print(f"p = {args.p}, nsample = {args.nsample}, nphi = {args.nphi}")
    print(f"measurement update = {args.measurement_update}")
    print(f"regions: |R1|={len(regions.r1)}, |R2|={len(regions.r2)}, |R3|={len(regions.r3)}")
    print(band_gap_report(evals, nocc))
    print()
    print(f"diag time       = {diag_time: .3f} s")
    print(f"sampling time   = {mc_time: .3f} s")
    print(f"total time      = {total_time: .3f} s")
    print(f"mean #measured  = {np.mean(measured_counts): .3f} / {nsites}")
    print(f"sqrt-ratio mean = {np.mean(sqrt_ratios): .3e}, std = {np.std(sqrt_ratios): .3e}")
    print()
    print(f"winding numerator   = {c_num: .8f}")
    print(f"winding denominator = {c_den: .8f}")
    print(f"winding ratio       = {c_ratio: .8f}")
    print(f"min |numerator|     = {np.min(np.abs(numerator)): .3e}")
    print(f"min |denominator|   = {np.min(np.abs(denominator)): .3e}")
    print(f"min |ratio|         = {np.min(np.abs(ratio)): .3e}")
    print()
    print("per-sample spread over phi")
    print(f"mean |num sample std| = {np.mean(np.abs(numerator_std)): .3e}")
    print(f"max  |num sample std| = {np.max(np.abs(numerator_std)): .3e}")
    print(f"mean |den sample std| = {np.mean(np.abs(denominator_std)): .3e}")
    print(f"max  |den sample std| = {np.max(np.abs(denominator_std)): .3e}")
    print(f"mean |num stderr|     = {np.mean(np.abs(numerator_stderr)): .3e}")
    print(f"mean |den stderr|     = {np.mean(np.abs(denominator_stderr)): .3e}")
    print()
    print("phi, numerator, num_std, denominator, den_std, ratio")
    for phi, num, num_std, den, den_std, rat in zip(
        phis, numerator, numerator_std, denominator, denominator_std, ratio
    ):
        print(
            f"{phi: .8f}  "
            f"{num.real: .8e}{num.imag:+.8e}j  "
            f"{num_std.real: .8e}{num_std.imag:+.8e}j  "
            f"{den.real: .8e}{den.imag:+.8e}j  "
            f"{den_std.real: .8e}{den_std.imag:+.8e}j  "
            f"{rat.real: .8e}{rat.imag:+.8e}j"
        )

    if args.save.lower() != "none":
        ensure_parent_dir(args.save)
        np.savez(
            args.save,
            phis=phis,
            numerator=numerator,
            denominator=denominator,
            numerator_samples=numerator_samples,
            denominator_samples=denominator_samples,
            numerator_std=numerator_std,
            denominator_std=denominator_std,
            numerator_stderr=numerator_stderr,
            denominator_stderr=denominator_stderr,
            ratio=ratio,
            phase_numerator=phase_num,
            phase_denominator=phase_den,
            phase_ratio=phase_ratio,
            phase_ratio_derivative=phase_ratio_derivative,
            measured_counts=measured_counts,
            sqrt_ratios=sqrt_ratios,
            lx=args.lx,
            ly=args.ly,
            q=args.q,
            width=args.width,
            gap=args.gap,
            p=args.p,
            nsample=args.nsample,
            nphi=args.nphi,
            open_x=args.open_x,
            measurement_update=args.measurement_update,
            trajectory_mode=args.trajectory_mode,
        )
        print(f"saved arrays to {args.save}")

    if args.plot.lower() != "none":
        save_phase_derivative_plot(
            args.plot,
            phis,
            phase_ratio_derivative,
            c_ratio,
            args.p,
            args.nsample,
            args.lx,
            args.ly,
            args.q,
        )
        print(f"saved phase-derivative plot to {args.plot}")


if __name__ == "__main__":
    main()
