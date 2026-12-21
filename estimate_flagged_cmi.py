#!/usr/bin/env python3
"""Estimate flagged-dephasing entropies and CMI for Hofstadter regions.

For a region R, the local flagged channel is sampled only on sites in R:
each site is left unmeasured with probability 1-p, or measured in the number
basis with probability p.  The estimator uses

    S(R_flagged) = E_m[-log P_R(m) + S(rho_R | m)],

where the conditional Gaussian entropy is evaluated from the remaining
restricted orbital frame after the measured sites are removed.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sample_flagged_dephasing import householder_nullspace
from verify_single_copy import band_gap_report, hofstadter_hamiltonian, occupied_orbitals, site


@dataclass(frozen=True)
class RegionSet:
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    ab: np.ndarray
    bc: np.ndarray
    abc: np.ndarray


@dataclass
class EntropyEstimate:
    name: str
    size: int
    mean: float
    stderr: float
    classical_mean: float
    quantum_mean: float
    quantum_stderr: float
    sample_count: int


def square_sites(lx: int, ly: int, side: int) -> np.ndarray:
    """Return a centered square on the torus."""
    if side < 1:
        raise ValueError("Square side must be positive.")
    if side > lx or side > ly:
        raise ValueError("Square side must fit inside both torus directions.")

    x0 = lx // 2 - side // 2
    y0 = ly // 2 - side // 2
    return np.array(
        [site((x0 + dx) % lx, (y0 + dy) % ly, ly) for dx in range(side) for dy in range(side)],
        dtype=np.int64,
    )


def make_regions(lx: int, ly: int, ring_l: int) -> RegionSet:
    if ring_l < 0:
        raise ValueError("--ring-l must be nonnegative.")

    nsites = lx * ly
    all_sites = np.arange(nsites, dtype=np.int64)
    a = square_sites(lx, ly, 2)
    ab = square_sites(lx, ly, 2 * ring_l + 2)

    in_a = np.zeros(nsites, dtype=bool)
    in_ab = np.zeros(nsites, dtype=bool)
    in_a[a] = True
    in_ab[ab] = True

    b = all_sites[in_ab & ~in_a]
    c = all_sites[~in_ab]
    bc = all_sites[~in_a]
    return RegionSet(a=a, b=b, c=c, ab=ab, bc=bc, abc=all_sites)


def binary_entropy(eigs: np.ndarray, tol: float) -> float:
    vals = np.clip(eigs.real, 0.0, 1.0)
    mask = (vals > tol) & (vals < 1.0 - tol)
    vals = vals[mask]
    if vals.size == 0:
        return 0.0
    return float(np.sum(-vals * np.log(vals) - (1.0 - vals) * np.log1p(-vals)))


def gaussian_entropy_from_orbitals(q_region: np.ndarray, tol: float) -> float:
    if q_region.size == 0:
        return 0.0
    singular_values = np.linalg.svd(q_region, compute_uv=False)
    return binary_entropy(singular_values**2, tol)


def remove_row(q_active: np.ndarray, local_index: int) -> np.ndarray:
    q_rest = np.empty((q_active.shape[0] - 1, q_active.shape[1]), dtype=q_active.dtype)
    q_rest[:local_index, :] = q_active[:local_index, :]
    q_rest[local_index:, :] = q_active[local_index + 1 :, :]
    return q_rest


def measure_and_remove_site(
    q_active: np.ndarray,
    local_index: int,
    outcome: int,
    probability: float,
    tol: float,
) -> np.ndarray:
    """Condition on one local number measurement and remove the measured row."""
    row = q_active[local_index, :]

    if outcome == 1:
        if probability < tol:
            raise ValueError("Cannot condition on an occupied outcome with zero probability.")

        nrows, nocc = q_active.shape
        if nrows >= 100 and nocc < 96:
            q_rest = remove_row(q_active, local_index)
            basis = householder_nullspace(row, tol)
            return q_rest @ basis

        x = row.conjugate() / np.sqrt(probability)
        phase = 1.0 + 0.0j if abs(x[0]) < tol else x[0] / abs(x[0])
        alpha = -phase
        vector = x.copy()
        vector[0] -= alpha
        vector_norm_sq = float(np.vdot(vector, vector).real)

        q_child = np.empty((nrows - 1, nocc - 1), dtype=q_active.dtype)
        q_child[:local_index, :] = q_active[:local_index, 1:]
        q_child[local_index:, :] = q_active[local_index + 1 :, 1:]

        if vector_norm_sq < tol:
            return q_child

        qv = q_active @ vector
        qv_rest = np.empty(nrows - 1, dtype=q_active.dtype)
        qv_rest[:local_index] = qv[:local_index]
        qv_rest[local_index:] = qv[local_index + 1 :]
        q_child -= (2.0 / vector_norm_sq) * qv_rest[:, None] * vector.conjugate()[None, 1:]
        return q_child

    if outcome == 2:
        if probability < tol:
            raise ValueError("Cannot condition on an empty outcome with zero probability.")
        q_rest = remove_row(q_active, local_index)
        p_occ = 1.0 - probability
        if p_occ < tol:
            return q_rest
        alpha = (1.0 / np.sqrt(probability) - 1.0) / p_occ
        q_rest += alpha * (q_rest @ row.conjugate())[:, None] * row[None, :]
        return q_rest

    raise ValueError("Outcome must be 1=occupied or 2=empty.")


def sample_region_entropy_once(
    q0: np.ndarray,
    region: np.ndarray,
    measurement_rate: float,
    rng: np.random.Generator,
    tol: float,
) -> tuple[float, float, float]:
    """Return total, classical, and conditional quantum entropy samples."""
    q_active = q0[region, :].copy()
    log_probability = 0.0
    local_index = 0

    while local_index < q_active.shape[0]:
        if measurement_rate <= 0.0:
            log_probability += 0.0
            local_index += 1
            continue

        if measurement_rate >= 1.0:
            should_measure = True
        else:
            should_measure = rng.random() < measurement_rate

        if not should_measure:
            log_probability += np.log1p(-measurement_rate)
            local_index += 1
            continue

        log_probability += np.log(measurement_rate)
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

        log_probability += np.log(conditional_probability)
        q_active = measure_and_remove_site(
            q_active,
            local_index,
            outcome,
            conditional_probability,
            tol,
        )

    quantum_entropy = gaussian_entropy_from_orbitals(q_active, tol)
    classical_sample = -log_probability
    return classical_sample + quantum_entropy, classical_sample, quantum_entropy


def estimate_region_entropy(
    name: str,
    q0: np.ndarray,
    region: np.ndarray,
    measurement_rate: float,
    nsample: int,
    rng: np.random.Generator,
    tol: float,
) -> EntropyEstimate:
    if nsample < 1:
        raise ValueError("--nsample must be positive.")

    samples = np.empty(nsample, dtype=np.float64)
    classical_samples = np.empty(nsample, dtype=np.float64)
    quantum_samples = np.empty(nsample, dtype=np.float64)

    for sample_index in range(nsample):
        samples[sample_index], classical_samples[sample_index], quantum_samples[sample_index] = (
            sample_region_entropy_once(q0, region, measurement_rate, rng, tol)
        )

    ddof = 1 if nsample > 1 else 0
    stderr = float(np.std(samples, ddof=ddof) / np.sqrt(nsample)) if nsample > 1 else 0.0
    quantum_stderr = (
        float(np.std(quantum_samples, ddof=ddof) / np.sqrt(nsample)) if nsample > 1 else 0.0
    )
    return EntropyEstimate(
        name=name,
        size=len(region),
        mean=float(np.mean(samples)),
        stderr=stderr,
        classical_mean=float(np.mean(classical_samples)),
        quantum_mean=float(np.mean(quantum_samples)),
        quantum_stderr=quantum_stderr,
        sample_count=nsample,
    )


def direct_gaussian_entropy(q0: np.ndarray, region: np.ndarray, tol: float) -> float:
    return gaussian_entropy_from_orbitals(q0[region, :], tol)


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

    start_time = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    regions = make_regions(args.lx, args.ly, args.ring_l)

    flux = 2.0 * np.pi / args.q
    nocc = nsites // args.q
    hamiltonian = hofstadter_hamiltonian(args.lx, args.ly, flux, pbc_x=True)
    evals, q0 = occupied_orbitals(hamiltonian, nocc)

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
    direct_cmi_p0_pure = direct_entropies["AB"] + direct_entropies["A"] - direct_entropies["B"]

    estimates = {
        "AB": estimate_region_entropy(
            "AB", q0, regions.ab, args.p, args.nsample, rng, args.tol
        ),
        "BC": estimate_region_entropy(
            "BC", q0, regions.bc, args.p, args.nsample, rng, args.tol
        ),
        "B": estimate_region_entropy("B", q0, regions.b, args.p, args.nsample, rng, args.tol),
        "ABC": estimate_region_entropy(
            "ABC", q0, regions.abc, args.p, args.nsample, rng, args.tol
        ),
    }
    cmi = estimates["AB"].mean + estimates["BC"].mean - estimates["B"].mean - estimates["ABC"].mean
    cmi_stderr = float(
        np.sqrt(
            estimates["AB"].stderr**2
            + estimates["BC"].stderr**2
            + estimates["B"].stderr**2
            + estimates["ABC"].stderr**2
        )
    )

    elapsed = time.perf_counter() - start_time

    print("Flagged-dephasing entropy and CMI estimator")
    print(f"flux = 2*pi/{args.q}, lattice = {args.lx} x {args.ly}, nocc = {nocc}")
    print(f"p = {args.p}, nsample per entropy = {args.nsample}, seed = {args.seed}")
    print(f"A = 2x2 centered square, AB side = {2 * args.ring_l + 2}, C = complement of AB")
    print(
        f"|A|={len(regions.a)}, |B|={len(regions.b)}, |C|={len(regions.c)}, "
        f"|AB|={len(regions.ab)}, |BC|={len(regions.bc)}, |ABC|={len(regions.abc)}"
    )
    print(band_gap_report(evals, nocc))
    print()
    print("direct p=0 Gaussian entropies")
    for name in ("A", "B", "AB", "BC", "ABC"):
        print(f"S0({name:3s}) = {direct_entropies[name]: .12f}")
    print(f"I0(A:C|B) direct       = {direct_cmi_p0: .12f}")
    print(f"I0(A:C|B) pure shortcut = {direct_cmi_p0_pure: .12f}")
    print()
    print("flagged entropy estimates")
    print("region  size    S_mean        stderr       classical     quantum       q_stderr")
    for name in ("AB", "BC", "B", "ABC"):
        est = estimates[name]
        print(
            f"{name:5s} {est.size:5d}  {est.mean: .10f}  {est.stderr: .3e}  "
            f"{est.classical_mean: .10f}  {est.quantum_mean: .10f}  {est.quantum_stderr: .3e}"
        )
    print()
    print(f"I(A:C|B) flagged estimate = {cmi: .10f} +/- {cmi_stderr:.3e}")
    print(f"elapsed time              = {elapsed: .3f} s")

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
            direct_cmi_p0_pure=direct_cmi_p0_pure,
            flagged_cmi=cmi,
            flagged_cmi_stderr=cmi_stderr,
            direct_entropy_names=np.array(list(direct_entropies.keys())),
            direct_entropy_values=np.array(list(direct_entropies.values())),
            estimate_names=np.array(["AB", "BC", "B", "ABC"]),
            estimate_means=np.array([estimates[name].mean for name in ("AB", "BC", "B", "ABC")]),
            estimate_stderr=np.array(
                [estimates[name].stderr for name in ("AB", "BC", "B", "ABC")]
            ),
            estimate_classical=np.array(
                [estimates[name].classical_mean for name in ("AB", "BC", "B", "ABC")]
            ),
            estimate_quantum=np.array(
                [estimates[name].quantum_mean for name in ("AB", "BC", "B", "ABC")]
            ),
        )
        print(f"saved arrays to {args.save}")


if __name__ == "__main__":
    main()
