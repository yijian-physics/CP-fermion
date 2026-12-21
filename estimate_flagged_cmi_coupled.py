#!/usr/bin/env python3
"""Coupled estimator for flagged-dephasing CMI.

This keeps `estimate_flagged_cmi.py` as the independent-entropy reference.
Here each Monte Carlo sample draws one full record on ABC and replays its
restrictions on AB, BC, and B.  The per-sample estimator is

    log P_ABC + log P_B - log P_AB - log P_BC
    + S(Q_AB|m_AB) + S(Q_BC|m_BC) - S(Q_B|m_B) - S(Q_ABC|m_ABC).

The first line is the classical flag CMI contribution; the second line is the
residual quantum entropy contribution.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from estimate_flagged_cmi import (
    direct_gaussian_entropy,
    gaussian_entropy_from_orbitals,
    make_regions,
    measure_and_remove_site,
)
from verify_single_copy import band_gap_report, hofstadter_hamiltonian, occupied_orbitals


@dataclass
class RegionReplay:
    log_probability: float
    quantum_entropy: float
    measured_count: int


@dataclass
class CoupledEstimate:
    classical_mean: float
    classical_stderr: float
    quantum_mean: float
    quantum_stderr: float
    total_mean: float
    total_stderr: float
    sample_count: int


def stderr(samples: np.ndarray) -> float:
    if len(samples) <= 1:
        return 0.0
    return float(np.std(samples, ddof=1) / np.sqrt(len(samples)))


def log_unmeasured_probability(measurement_rate: float) -> float:
    if measurement_rate >= 1.0:
        return -np.inf
    return float(np.log1p(-measurement_rate))


def log_measured_probability(measurement_rate: float) -> float:
    if measurement_rate <= 0.0:
        return -np.inf
    return float(np.log(measurement_rate))


def sample_record_on_region(
    q0: np.ndarray,
    region: np.ndarray,
    nsites: int,
    measurement_rate: float,
    rng: np.random.Generator,
    tol: float,
) -> tuple[np.ndarray, RegionReplay]:
    """Sample a flagged record on `region` and return its local replay data."""
    record = np.zeros(nsites, dtype=np.int8)
    q_active = q0[region, :].copy()
    log_probability = 0.0
    measured_count = 0
    local_index = 0

    for global_site in region:
        if measurement_rate <= 0.0:
            local_index += 1
            continue

        should_measure = measurement_rate >= 1.0 or rng.random() < measurement_rate
        if not should_measure:
            log_probability += log_unmeasured_probability(measurement_rate)
            local_index += 1
            continue

        log_probability += log_measured_probability(measurement_rate)
        row = q_active[local_index, :]
        p_occ = float(np.vdot(row, row).real)
        p_occ = min(max(p_occ, 0.0), 1.0)

        if p_occ <= tol:
            outcome = 2
            conditional_probability = 1.0
        elif 1.0 - p_occ <= tol:
            outcome = 1
            conditional_probability = 1.0
        elif rng.random() < p_occ:
            outcome = 1
            conditional_probability = p_occ
        else:
            outcome = 2
            conditional_probability = 1.0 - p_occ

        record[int(global_site)] = outcome
        measured_count += 1
        log_probability += float(np.log(conditional_probability))
        q_active = measure_and_remove_site(
            q_active,
            local_index,
            outcome,
            conditional_probability,
            tol,
        )

    return record, RegionReplay(
        log_probability=log_probability,
        quantum_entropy=gaussian_entropy_from_orbitals(q_active, tol),
        measured_count=measured_count,
    )


def replay_record_on_region(
    q0: np.ndarray,
    region: np.ndarray,
    record: np.ndarray,
    measurement_rate: float,
    tol: float,
) -> RegionReplay:
    """Compute log P_R(m_R) and S(Q_R|m_R) by replaying a restricted record."""
    q_active = q0[region, :].copy()
    log_probability = 0.0
    measured_count = 0
    local_index = 0

    for global_site in region:
        outcome = int(record[int(global_site)])
        if outcome == 0:
            log_probability += log_unmeasured_probability(measurement_rate)
            local_index += 1
            continue

        if outcome not in (1, 2):
            raise ValueError("Record outcomes must be 0=unmeasured, 1=occupied, or 2=empty.")

        log_probability += log_measured_probability(measurement_rate)
        row = q_active[local_index, :]
        p_occ = float(np.vdot(row, row).real)
        p_occ = min(max(p_occ, 0.0), 1.0)
        conditional_probability = p_occ if outcome == 1 else 1.0 - p_occ
        if conditional_probability < tol:
            raise ValueError(
                f"Restricted record has near-zero probability at site {int(global_site)}."
            )

        measured_count += 1
        log_probability += float(np.log(conditional_probability))
        q_active = measure_and_remove_site(
            q_active,
            local_index,
            outcome,
            conditional_probability,
            tol,
        )

    return RegionReplay(
        log_probability=log_probability,
        quantum_entropy=gaussian_entropy_from_orbitals(q_active, tol),
        measured_count=measured_count,
    )


def estimate_coupled_cmi(
    q0: np.ndarray,
    regions,
    measurement_rate: float,
    nsample: int,
    rng: np.random.Generator,
    tol: float,
) -> tuple[CoupledEstimate, dict[str, np.ndarray]]:
    if nsample < 1:
        raise ValueError("--nsample must be positive.")

    nsites = q0.shape[0]
    classical_samples = np.empty(nsample, dtype=np.float64)
    quantum_samples = np.empty(nsample, dtype=np.float64)
    total_samples = np.empty(nsample, dtype=np.float64)
    measured_counts = np.empty(nsample, dtype=np.int64)

    for sample_index in range(nsample):
        record, abc = sample_record_on_region(
            q0,
            regions.abc,
            nsites,
            measurement_rate,
            rng,
            tol,
        )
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
        classical_samples[sample_index] = classical
        quantum_samples[sample_index] = quantum
        total_samples[sample_index] = classical + quantum
        measured_counts[sample_index] = abc.measured_count

    estimate = CoupledEstimate(
        classical_mean=float(np.mean(classical_samples)),
        classical_stderr=stderr(classical_samples),
        quantum_mean=float(np.mean(quantum_samples)),
        quantum_stderr=stderr(quantum_samples),
        total_mean=float(np.mean(total_samples)),
        total_stderr=stderr(total_samples),
        sample_count=nsample,
    )
    samples = {
        "classical": classical_samples,
        "quantum": quantum_samples,
        "total": total_samples,
        "measured_counts": measured_counts,
    }
    return estimate, samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lx", type=int, default=24)
    parser.add_argument("--ly", type=int, default=24)
    parser.add_argument("--q", type=int, default=4, help="flux denominator: flux=2*pi/q")
    parser.add_argument("--ring-l", type=int, default=2, help="AB side length is 2*l+2")
    parser.add_argument("--p", type=float, default=0.1, help="flagged measurement rate")
    parser.add_argument("--nsample", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--tol", type=float, default=1e-12)
    parser.add_argument("--save", default="none", help="optional .npz output path")
    return parser.parse_args()


def ensure_parent_dir(path: str) -> None:
    parent = Path(path).expanduser().parent
    if str(parent) not in ("", "."):
        parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.p <= 1.0:
        raise ValueError("--p must lie in [0, 1].")

    nsites = args.lx * args.ly
    if nsites % args.q != 0:
        raise ValueError("Choose lx * ly divisible by q.")
    if args.lx % args.q != 0:
        raise ValueError("Default square torus in this gauge needs lx divisible by q.")

    start_total = time.perf_counter()
    start_ham = time.perf_counter()
    flux = 2.0 * np.pi / args.q
    nocc = nsites // args.q
    hamiltonian = hofstadter_hamiltonian(args.lx, args.ly, flux, pbc_x=True)
    ham_time = time.perf_counter() - start_ham

    start_diag = time.perf_counter()
    evals, q0 = occupied_orbitals(hamiltonian, nocc)
    diag_time = time.perf_counter() - start_diag

    regions = make_regions(args.lx, args.ly, args.ring_l)
    direct_entropies = {
        "A": direct_gaussian_entropy(q0, regions.a, args.tol),
        "B": direct_gaussian_entropy(q0, regions.b, args.tol),
        "AB": direct_gaussian_entropy(q0, regions.ab, args.tol),
        "BC": direct_gaussian_entropy(q0, regions.bc, args.tol),
        "ABC": direct_gaussian_entropy(q0, regions.abc, args.tol),
    }
    direct_cmi_p0 = (
        direct_entropies["AB"]
        + direct_entropies["BC"]
        - direct_entropies["B"]
        - direct_entropies["ABC"]
    )

    rng = np.random.default_rng(args.seed)
    start_mc = time.perf_counter()
    estimate, samples = estimate_coupled_cmi(
        q0,
        regions,
        args.p,
        args.nsample,
        rng,
        args.tol,
    )
    mc_time = time.perf_counter() - start_mc
    total_time = time.perf_counter() - start_total

    print("Coupled flagged-dephasing CMI estimator")
    print(f"flux = 2*pi/{args.q}, lattice = {args.lx} x {args.ly}, nocc = {nocc}")
    print(f"p = {args.p}, nsample = {args.nsample}, seed = {args.seed}")
    print(f"A = 2x2 centered square, AB side = {2 * args.ring_l + 2}, C = complement of AB")
    print(
        f"|A|={len(regions.a)}, |B|={len(regions.b)}, |C|={len(regions.c)}, "
        f"|AB|={len(regions.ab)}, |BC|={len(regions.bc)}, |ABC|={len(regions.abc)}"
    )
    print(band_gap_report(evals, nocc))
    print()
    print(f"Hamiltonian build time = {ham_time: .6f} s")
    print(f"Diagonalization time   = {diag_time: .6f} s")
    print(f"Monte Carlo time       = {mc_time: .6f} s")
    print(f"Total time             = {total_time: .6f} s")
    print()
    print("direct p=0 Gaussian entropies")
    for name in ("A", "B", "AB", "BC", "ABC"):
        print(f"S0({name:3s}) = {direct_entropies[name]: .12f}")
    print(f"I0(A:C|B) direct = {direct_cmi_p0: .12f}")
    print()
    print("coupled CMI estimates")
    print(f"classical mean   = {estimate.classical_mean: .12f}")
    print(f"classical stderr = {estimate.classical_stderr: .6e}")
    print(f"quantum mean     = {estimate.quantum_mean: .12f}")
    print(f"quantum stderr   = {estimate.quantum_stderr: .6e}")
    print(f"total CMI mean   = {estimate.total_mean: .12f}")
    print(f"total CMI stderr = {estimate.total_stderr: .6e}")
    print(f"mean #measured   = {np.mean(samples['measured_counts']): .6f} / {nsites}")

    if args.save.lower() != "none":
        ensure_parent_dir(args.save)
        np.savez(
            args.save,
            lx=args.lx,
            ly=args.ly,
            q=args.q,
            ring_l=args.ring_l,
            p=args.p,
            nsample=args.nsample,
            seed=args.seed,
            direct_cmi_p0=direct_cmi_p0,
            classical_samples=samples["classical"],
            quantum_samples=samples["quantum"],
            total_samples=samples["total"],
            measured_counts=samples["measured_counts"],
            classical_mean=estimate.classical_mean,
            classical_stderr=estimate.classical_stderr,
            quantum_mean=estimate.quantum_mean,
            quantum_stderr=estimate.quantum_stderr,
            total_mean=estimate.total_mean,
            total_stderr=estimate.total_stderr,
        )
        print(f"saved arrays to {args.save}")


if __name__ == "__main__":
    main()
