#!/usr/bin/env python3
"""Direct Slater overlap for partial AP translation plus charge rotation.

This is the deliberately clean occupied-orbital implementation.  The
Hamiltonian uses flux +2*pi/q and is put in the boundary-AP gauge: hopping
across y=Ly-1 -> 0 gets a minus sign.  Passing --conjugate complex-conjugates
the occupied orbitals, giving the opposite-flux copy in this gauge.  The
one-body operator on the left half A is

    u_A = U_A(phi) T_AP,A(m),      m = Ly / n,      phi = p*pi/n,

where T_AP,A shifts y by m sites and contributes a minus sign exactly when
the shift crosses the AP boundary.  Outside A the operator is the identity.

For occupied one-body orbitals Q, the many-body overlap is evaluated directly:

    <Psi|U(u)|Psi> = det(Q^dagger u Q).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from verify_single_copy import occupied_orbitals, site


@dataclass(frozen=True)
class OrbitalCase:
    ly: int
    n: int
    p: int
    nocc: int
    gap: float
    overlap: complex


def parse_int_list(text: str) -> list[int]:
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def parse_case_specs(text: str) -> list[tuple[int, int]]:
    """Parse specs like '3:15,30,45;5:15,30,45' into (Ly, n) pairs."""
    pairs: list[tuple[int, int]] = []
    for block in text.split(";"):
        block = block.strip()
        if not block:
            continue
        if ":" not in block:
            raise ValueError("--cases entries must look like n:Ly1,Ly2,...")
        n_text, ly_text = block.split(":", 1)
        n = int(n_text.strip())
        for ly in parse_int_list(ly_text):
            pairs.append((ly, n))
    return pairs


def hofstadter_open_cylinder_boundary_ap(
    lx: int,
    ly: int,
    q: int,
) -> np.ndarray:
    """Open-x Hofstadter Hamiltonian with APBC in y in boundary gauge."""
    flux = 2.0 * np.pi / q
    hamiltonian = np.zeros((lx * ly, lx * ly), dtype=np.complex128)

    for x in range(lx):
        for y in range(ly):
            i = site(x, y, ly)

            if x + 1 < lx:
                j = site(x + 1, y, ly)
                hamiltonian[i, j] += 1.0
                hamiltonian[j, i] += 1.0

            yp = (y + 1) % ly
            j = site(x, yp, ly)
            boundary_phase = -1.0 if y + 1 == ly else 1.0
            amp_y = boundary_phase * np.exp(1j * flux * x)
            hamiltonian[i, j] += amp_y
            hamiltonian[j, i] += amp_y.conjugate()

    return hamiltonian


def ap_translation_crossing_phase(y: int, ly: int, shift: int) -> tuple[int, float]:
    shifted = y + shift
    wraps = int(np.floor(shifted / ly))
    return shifted % ly, -1.0 if wraps % 2 else 1.0


def partial_translation_charge_operator(
    lx: int,
    ly: int,
    n: int,
    cut_x: int,
    p: int,
) -> np.ndarray:
    """Full one-body matrix for U_A(p*pi/n) T_AP,A(Ly/n)."""
    if ly % n != 0:
        raise ValueError(f"Ly={ly} is not divisible by n={n}.")

    shift = ly // n
    charge_phase = np.exp(1j * p * np.pi / n)
    operator = np.eye(lx * ly, dtype=np.complex128)

    for x in range(cut_x):
        for y in range(ly):
            source = site(x, y, ly)
            target_y, crossing_phase = ap_translation_crossing_phase(y, ly, shift)
            target = site(x, target_y, ly)
            operator[source, source] = 0.0
            operator[target, source] = charge_phase * crossing_phase

    return operator


def slater_overlap(orbitals: np.ndarray, operator: np.ndarray) -> complex:
    matrix = orbitals.conjugate().T @ operator @ orbitals
    sign, logabs = np.linalg.slogdet(matrix)
    return sign * np.exp(logabs)


def compute_case(
    lx: int,
    ly: int,
    q: int,
    n: int,
    p: int,
    filled_bands: int,
    cut_x: int,
    conjugate: bool,
) -> OrbitalCase:
    if (lx * ly) % q != 0:
        raise ValueError(f"lx*ly={lx * ly} must be divisible by q={q}.")
    if ly % n != 0:
        raise ValueError(f"Ly={ly} must be divisible by n={n}.")

    nocc = filled_bands * lx * ly // q
    hamiltonian = hofstadter_open_cylinder_boundary_ap(lx, ly, q)
    evals, orbitals = occupied_orbitals(hamiltonian, nocc)
    if conjugate:
        orbitals = orbitals.conjugate()
    operator = partial_translation_charge_operator(lx, ly, n, cut_x, p)
    overlap = slater_overlap(orbitals, operator)

    return OrbitalCase(
        ly=ly,
        n=n,
        p=p,
        nocc=nocc,
        gap=float(evals[nocc] - evals[nocc - 1]),
        overlap=overlap,
    )


def ensure_parent_dir(path: str) -> None:
    parent = Path(path).expanduser().parent
    if str(parent) not in ("", "."):
        parent.mkdir(parents=True, exist_ok=True)


def save_results(path: str, results: list[OrbitalCase], args: argparse.Namespace) -> None:
    if path.lower() == "none":
        return
    ensure_parent_dir(path)
    np.savez(
        path,
        ly=np.array([item.ly for item in results], dtype=np.int64),
        n=np.array([item.n for item in results], dtype=np.int64),
        p=np.array([item.p for item in results], dtype=np.int64),
        nocc=np.array([item.nocc for item in results], dtype=np.int64),
        gap=np.array([item.gap for item in results], dtype=float),
        overlap=np.array([item.overlap for item in results], dtype=np.complex128),
        lx=args.lx,
        q=args.q,
        filled_bands=args.filled_bands,
        conjugate=args.conjugate,
        cut_x=args.cut_x,
    )


def save_plot(path: str, results: list[OrbitalCase]) -> None:
    if path.lower() == "none":
        return
    import matplotlib.pyplot as plt

    ensure_parent_dir(path)
    ns = sorted({item.n for item in results})
    fig, axes = plt.subplots(1, len(ns), figsize=(5.2 * len(ns), 4.0), constrained_layout=True)
    if len(ns) == 1:
        axes = [axes]

    for ax, n in zip(axes, ns):
        subset = sorted((item for item in results if item.n == n), key=lambda item: item.ly)
        lys = np.array([item.ly for item in subset])
        phases = np.unwrap(np.angle([item.overlap for item in subset]))
        ax.plot(lys, phases, marker="o", linewidth=1.4, markersize=4.0)
        ax.set_title(f"n={n}, p={subset[0].p}")
        ax.set_xlabel(r"$L_y$")
        ax.set_ylabel(r"$\arg \det(Q^\dagger u Q)$")
        ax.grid(True, alpha=0.25)

    fig.savefig(path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lx", type=int, default=20)
    parser.add_argument("--q", type=int, default=5)
    parser.add_argument("--filled-bands", type=int, default=1)
    parser.add_argument(
        "--cases",
        default="3:15,30,45,60,75;5:15,30,45,60,75",
        help="semicolon-separated n:Ly-list scan; use empty string to use --ly-list x --ns",
    )
    parser.add_argument("--ly-list", default="15,30,45,60,75")
    parser.add_argument("--ns", default="3,5")
    parser.add_argument("--p", type=int, default=1, help="charge angle is phi = p*pi/n")
    parser.add_argument(
        "--conjugate",
        action="store_true",
        help="complex-conjugate the occupied orbitals before computing the overlap",
    )
    parser.add_argument("--cut-x", type=int, default=0, help="default 0 means lx//2")
    parser.add_argument("--save", default="data/orbital_translation_charge_overlap.npz")
    parser.add_argument("--plot", default="data/orbital_translation_charge_overlap.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    case_pairs = parse_case_specs(args.cases) if args.cases.strip() else []
    if not case_pairs:
        case_pairs = [(ly, n) for ly in parse_int_list(args.ly_list) for n in parse_int_list(args.ns)]

    args.cut_x = args.cut_x if args.cut_x > 0 else args.lx // 2
    if not (0 < args.cut_x < args.lx):
        raise ValueError("--cut-x must lie between 1 and lx-1.")

    results: list[OrbitalCase] = []
    print("Direct occupied-orbital AP translation plus charge rotation")
    print(
        f"lx={args.lx}, q={args.q}, cut_x={args.cut_x}, "
        f"p={args.p}, phi=p*pi/n, flux=+2*pi/q, conjugate={args.conjugate}"
    )
    print()

    for ly, n in case_pairs:
        result = compute_case(
            args.lx,
            ly,
            args.q,
            n,
            args.p,
            args.filled_bands,
            args.cut_x,
            args.conjugate,
        )
        results.append(result)
        print(
            f"Ly={ly:3d}, n={n:2d}, p={args.p:3d}, nocc={result.nocc:4d}, "
            f"gap={result.gap: .6e}, arg={np.angle(result.overlap): .8f}, "
            f"|overlap|={abs(result.overlap): .3e}"
        )

    save_results(args.save, results, args)
    save_plot(args.plot, results)
    if args.save.lower() != "none":
        print(f"saved arrays to {args.save}")
    if args.plot.lower() != "none":
        print(f"saved plot to {args.plot}")


if __name__ == "__main__":
    main()
