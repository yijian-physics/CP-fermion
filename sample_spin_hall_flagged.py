#!/usr/bin/env python3
"""Sample the canonical-purification spin-Hall partial-translation diagnostic.

The geometry is an open-x, AP-y Hofstadter cylinder at filling 1/q.  The first
copy uses the occupied orbitals Q of flux +2*pi/q and the second copy uses
Q.conjugate(), representing the opposite-flux layer in this gauge.

For n=3, the default estimator is

    < U_A(pi/3) U_A'(pi) T_AA'(2*pi/3) >

in the canonical purification of the flagged-dephased state.  A sampled record
is split as m=(m_A,m_B).  We sample B first, save its post-measurement orbitals,
then sample A and replay the translated A record from the same saved B state.
This uses

    sqrt(p(T m_A | m_B) / p(m_A | m_B))

instead of recomputing the shared B probability.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sample_flagged_dephasing import (
    MeasurementUpdate,
    apply_measurement_subset,
    fast_measure_site_orbitals,
    reference_measure_site_orbitals,
    slater_overlap_u,
)
from verify_higher_hall_orbitals import (
    ap_translation_crossing_phase,
    hofstadter_open_cylinder_boundary_ap,
)
from verify_single_copy import occupied_orbitals, site


@dataclass(frozen=True)
class SpinHallEstimate:
    value: complex
    stderr_complex: complex
    phase: float
    phase_stderr: float
    amplitude: float
    mean_measured_a: float
    mean_measured_b: float
    mean_sqrt_ratio: float
    std_sqrt_ratio: float
    diag_time: float
    sample_time: float
    total_time: float


def ensure_parent_dir(path: str) -> None:
    parent = Path(path).expanduser().parent
    if str(parent) not in ("", "."):
        parent.mkdir(parents=True, exist_ok=True)


def half_cylinder_sites(lx: int, ly: int, cut_x: int) -> tuple[np.ndarray, np.ndarray]:
    a_sites: list[int] = []
    b_sites: list[int] = []
    for x in range(lx):
        target = a_sites if x < cut_x else b_sites
        for y in range(ly):
            target.append(site(x, y, ly))
    return np.array(a_sites, dtype=np.int64), np.array(b_sites, dtype=np.int64)


def make_unset_record(
    nsites: int,
    candidate_sites: np.ndarray,
    measurement_rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    record = np.zeros(nsites, dtype=np.int8)
    measured = rng.random(len(candidate_sites)) < measurement_rate
    record[candidate_sites[measured]] = -1
    return record


def translate_a_record(record: np.ndarray, lx: int, ly: int, cut_x: int, n: int) -> np.ndarray:
    """Translate only the A flags in the same direction as T_A.

    For source y and target y'=(y+Ly/n) mod Ly, the convention is

        translated_record[x, y'] = record[x, y].

    Flags are permuted without the AP boundary sign.
    """
    if ly % n != 0:
        raise ValueError(f"Ly={ly} must be divisible by n={n}.")

    translated = record.copy()
    shift = ly // n
    for x in range(cut_x):
        for y in range(ly):
            source = site(x, y, ly)
            target = site(x, (y + shift) % ly, ly)
            translated[target] = record[source]
    return translated


def apply_partial_translation_charge(
    orbitals: np.ndarray,
    lx: int,
    ly: int,
    n: int,
    cut_x: int,
    charge_p: int,
) -> np.ndarray:
    """Apply U_A(p*pi/n) T_AP,A(2*pi/n) directly to orbital columns."""
    if ly % n != 0:
        raise ValueError(f"Ly={ly} must be divisible by n={n}.")

    shift = ly // n
    charge_phase = np.exp(1j * charge_p * np.pi / n)
    transformed = orbitals.copy()

    for x in range(cut_x):
        for y in range(ly):
            transformed[site(x, y, ly), :] = 0.0
        for y in range(ly):
            source = site(x, y, ly)
            target_y, crossing_phase = ap_translation_crossing_phase(y, ly, shift)
            target = site(x, target_y, ly)
            transformed[target, :] = charge_phase * crossing_phase * orbitals[source, :]

    return transformed


def gauge_free_measure_site_orbitals(
    q_parent: np.ndarray,
    measured_site: int,
    outcome: int,
    tol: float,
) -> tuple[np.ndarray, float]:
    """Projectively measure n_i without fixing the many-body Slater phase.

    This update is intended for doubled/conjugated observables where arbitrary
    occupied-frame gauges cancel.  The empty outcome uses the same rank-one
    orthonormalization as `fast_measure_site_orbitals`.  The occupied outcome
    applies a Householder reflector to concentrate the measured row into the
    first column, then replaces that first column by the site basis vector.
    """
    nsites, nocc = q_parent.shape
    row = q_parent[measured_site, :]
    p_occ = float(np.vdot(row, row).real)
    p_occ = min(max(p_occ, 0.0), 1.0)

    if outcome == 1:
        probability = p_occ
        if probability < tol:
            raise ValueError(f"Outcome n_{measured_site}=1 has probability {probability}.")

        x = row.conjugate() / np.sqrt(probability)
        phase = 1.0 + 0.0j if abs(x[0]) < tol else x[0] / abs(x[0])
        alpha = -phase
        vector = x.copy()
        vector[0] -= alpha
        vector_norm_sq = float(np.vdot(vector, vector).real)

        if vector_norm_sq < tol:
            q_rot = q_parent.copy()
        else:
            qv = q_parent @ vector
            q_rot = q_parent - (2.0 / vector_norm_sq) * qv[:, None] * vector.conjugate()[None, :]

        q_child = np.empty_like(q_parent)
        q_child[:, 0] = 0.0
        q_child[measured_site, 0] = 1.0
        if nocc > 1:
            q_child[:, 1:] = q_rot[:, 1:]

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

    else:
        raise ValueError("Measured outcome must be 1=occupied or 2=empty.")

    return q_child, probability


def spin_hall_sample(
    q0: np.ndarray,
    lx: int,
    ly: int,
    n: int,
    cut_x: int,
    charge_p_first: int,
    charge_p_second: int,
    measurement_rate: float,
    rng: np.random.Generator,
    tol: float,
    measurement_update: MeasurementUpdate,
    a_sites: np.ndarray,
    b_sites: np.ndarray,
) -> tuple[complex, float, int, int]:
    nsites = lx * ly

    record_b = make_unset_record(nsites, b_sites, measurement_rate, rng)
    q_b, _prob_b = apply_measurement_subset(
        q0,
        record_b,
        b_sites,
        rng,
        tol,
        measurement_update,
    )

    record = record_b.copy()
    record_a_unset = make_unset_record(nsites, a_sites, measurement_rate, rng)
    record[a_sites] = record_a_unset[a_sites]
    q_m, prob_a = apply_measurement_subset(
        q_b,
        record,
        a_sites,
        rng,
        tol,
        measurement_update,
    )

    translated_record = translate_a_record(record, lx, ly, cut_x, n)
    q_tm, prob_translated_a = apply_measurement_subset(
        q_b,
        translated_record,
        a_sites,
        None,
        tol,
        measurement_update,
    )

    sqrt_ratio = np.sqrt(prob_translated_a / prob_a)

    q_m_first = apply_partial_translation_charge(
        q_m,
        lx,
        ly,
        n,
        cut_x,
        charge_p_first,
    )
    first_factor = slater_overlap_u(q_tm, q_m_first)

    q_m_second = apply_partial_translation_charge(
        q_m.conjugate(),
        lx,
        ly,
        n,
        cut_x,
        charge_p_second,
    )
    second_factor = slater_overlap_u(q_tm.conjugate(), q_m_second)

    sample_value = sqrt_ratio * first_factor * second_factor
    measured_a = int(np.count_nonzero(record[a_sites]))
    measured_b = int(np.count_nonzero(record[b_sites]))
    return sample_value, float(sqrt_ratio), measured_a, measured_b


def estimate_spin_hall(
    q0: np.ndarray,
    lx: int,
    ly: int,
    n: int,
    cut_x: int,
    charge_p_first: int,
    charge_p_second: int,
    measurement_rate: float,
    nsample: int,
    seed: int,
    tol: float,
    measurement_update: MeasurementUpdate,
    diag_time: float,
) -> tuple[SpinHallEstimate, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    a_sites, b_sites = half_cylinder_sites(lx, ly, cut_x)

    samples = np.empty(nsample, dtype=np.complex128)
    sqrt_ratios = np.empty(nsample, dtype=np.float64)
    measured_a = np.empty(nsample, dtype=np.int64)
    measured_b = np.empty(nsample, dtype=np.int64)

    start_sample = time.perf_counter()
    for sample_index in range(nsample):
        samples[sample_index], sqrt_ratios[sample_index], measured_a[sample_index], measured_b[
            sample_index
        ] = spin_hall_sample(
            q0,
            lx,
            ly,
            n,
            cut_x,
            charge_p_first,
            charge_p_second,
            measurement_rate,
            rng,
            tol,
            measurement_update,
            a_sites,
            b_sites,
        )
    sample_time = time.perf_counter() - start_sample

    value = complex(np.mean(samples))
    ddof = 1 if nsample > 1 else 0
    sample_std = np.std(samples, ddof=ddof)
    stderr_scale = np.sqrt(nsample) if nsample > 0 else 1.0
    stderr_complex = complex(sample_std / stderr_scale)
    amplitude = float(abs(value))
    phase = float(np.angle(value))
    if amplitude > tol and nsample > 1:
        rotated_samples = samples * np.exp(-1j * phase)
        phase_stderr = float(np.std(rotated_samples.imag / amplitude, ddof=1) / np.sqrt(nsample))
    else:
        phase_stderr = np.inf
    total_time = diag_time + sample_time

    estimate = SpinHallEstimate(
        value=value,
        stderr_complex=stderr_complex,
        phase=phase,
        phase_stderr=phase_stderr,
        amplitude=amplitude,
        mean_measured_a=float(np.mean(measured_a)),
        mean_measured_b=float(np.mean(measured_b)),
        mean_sqrt_ratio=float(np.mean(sqrt_ratios)),
        std_sqrt_ratio=float(np.std(sqrt_ratios, ddof=ddof)),
        diag_time=diag_time,
        sample_time=sample_time,
        total_time=total_time,
    )
    arrays = {
        "samples": samples,
        "sqrt_ratios": sqrt_ratios,
        "measured_a": measured_a,
        "measured_b": measured_b,
    }
    return estimate, arrays


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lx", type=int, default=20)
    parser.add_argument("--ly", type=int, default=45)
    parser.add_argument("--q", type=int, default=5)
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--filled-bands", type=int, default=1)
    parser.add_argument("--charge-p-first", type=int, default=1)
    parser.add_argument("--charge-p-second", type=int, default=3)
    parser.add_argument("--measurement-rate", type=float, default=0.1)
    parser.add_argument("--nsample", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cut-x", type=int, default=0, help="default 0 means lx//2")
    parser.add_argument("--tol", type=float, default=1e-12)
    parser.add_argument(
        "--measurement-update",
        choices=("gauge-free", "fast", "reference"),
        default="gauge-free",
    )
    parser.add_argument("--save", default="data/spin_hall_flagged_sample.npz")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.measurement_update == "gauge-free":
        measurement_update = gauge_free_measure_site_orbitals
    elif args.measurement_update == "fast":
        measurement_update = fast_measure_site_orbitals
    else:
        measurement_update = reference_measure_site_orbitals

    args.cut_x = args.cut_x if args.cut_x > 0 else args.lx // 2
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
    if not (0.0 <= args.measurement_rate <= 1.0):
        raise ValueError("--measurement-rate must be in [0, 1].")

    nsites = args.lx * args.ly
    if nsites % args.q != 0:
        raise ValueError("Choose lx * ly divisible by q.")
    if not (1 <= args.filled_bands < args.q):
        raise ValueError("--filled-bands must be between 1 and q-1.")

    start_total = time.perf_counter()
    start_diag = time.perf_counter()
    hamiltonian = hofstadter_open_cylinder_boundary_ap(args.lx, args.ly, args.q)
    nocc = args.filled_bands * nsites // args.q
    evals, q0 = occupied_orbitals(hamiltonian, nocc)
    diag_time = time.perf_counter() - start_diag

    estimate, arrays = estimate_spin_hall(
        q0,
        args.lx,
        args.ly,
        args.n,
        args.cut_x,
        args.charge_p_first,
        args.charge_p_second,
        args.measurement_rate,
        args.nsample,
        args.seed,
        args.tol,
        measurement_update,
        diag_time,
    )
    total_wall_time = time.perf_counter() - start_total

    predicted_phase_plus = 2.0 * np.pi / 3.0
    predicted_phase_note = -2.0 * np.pi / 3.0
    c_from_plus_convention = estimate.phase / predicted_phase_plus
    c_from_note_convention = estimate.phase / predicted_phase_note

    print("Flagged spin-Hall partial-translation estimator")
    print(
        f"flux=+2*pi/{args.q}, lattice={args.lx}x{args.ly}, cut_x={args.cut_x}, "
        f"nocc={nocc}"
    )
    print(
        f"n={args.n}, charge p first={args.charge_p_first}, "
        f"charge p second={args.charge_p_second}"
    )
    print(
        f"measurement_rate={args.measurement_rate}, nsample={args.nsample}, "
        f"seed={args.seed}, update={args.measurement_update}"
    )
    print(f"single-particle gap = {float(evals[nocc] - evals[nocc - 1]): .6e}")
    print()
    print(f"T_spin              = {estimate.value.real: .10e}{estimate.value.imag:+.10e}j")
    print(f"|T_spin|            = {estimate.amplitude: .10e}")
    print(f"arg T_spin          = {estimate.phase: .10f} +/- {estimate.phase_stderr:.3e}")
    print(f"C from +2pi/3 conv. = {c_from_plus_convention: .10f}")
    print(f"C from -2pi/3 note  = {c_from_note_convention: .10f}")
    print()
    print(f"mean #measured A    = {estimate.mean_measured_a: .3f} / {len(half_cylinder_sites(args.lx, args.ly, args.cut_x)[0])}")
    print(f"mean #measured B    = {estimate.mean_measured_b: .3f} / {len(half_cylinder_sites(args.lx, args.ly, args.cut_x)[1])}")
    print(f"sqrt-ratio mean     = {estimate.mean_sqrt_ratio: .3e}")
    print(f"sqrt-ratio std      = {estimate.std_sqrt_ratio: .3e}")
    print()
    print(f"diag time           = {estimate.diag_time: .3f} s")
    print(f"sampling time       = {estimate.sample_time: .3f} s")
    print(f"total compute time  = {estimate.total_time: .3f} s")
    print(f"total wall time     = {total_wall_time: .3f} s")

    if args.save.lower() != "none":
        ensure_parent_dir(args.save)
        np.savez(
            args.save,
            estimate=estimate.value,
            stderr_complex=estimate.stderr_complex,
            phase=estimate.phase,
            phase_stderr=estimate.phase_stderr,
            amplitude=estimate.amplitude,
            samples=arrays["samples"],
            sqrt_ratios=arrays["sqrt_ratios"],
            measured_a=arrays["measured_a"],
            measured_b=arrays["measured_b"],
            lx=args.lx,
            ly=args.ly,
            q=args.q,
            n=args.n,
            filled_bands=args.filled_bands,
            nocc=nocc,
            cut_x=args.cut_x,
            charge_p_first=args.charge_p_first,
            charge_p_second=args.charge_p_second,
            measurement_rate=args.measurement_rate,
            nsample=args.nsample,
            seed=args.seed,
            measurement_update=args.measurement_update,
            gap=float(evals[nocc] - evals[nocc - 1]),
            diag_time=estimate.diag_time,
            sample_time=estimate.sample_time,
            total_time=estimate.total_time,
        )
        print(f"saved arrays to {args.save}")


if __name__ == "__main__":
    main()
