#!/usr/bin/env python3
"""Verify the single-copy Chern-number diagnostic on a free Hofstadter state.

This script implements Eq. (5), normalized as in Eq. (73), of

    "Extraction of many-body Chern number from a single wave function"
    arXiv:2005.13677.

For a Slater determinant |Psi>, every operator in the diagnostic is a
number-conserving Gaussian unitary.  If Q contains the occupied one-body
orbitals and u is the corresponding one-body unitary, then

    <Psi| U(u) |Psi> = det(Q.conj().T @ u @ Q).

We use the Hofstadter Hamiltonian with flux 2*pi/q per plaquette, fill the
lowest Hofstadter band, and compute the phase winding of the literal
single-copy formula

    T_5(phi) = <W_R1(phi)^dag S_13 W_R1(phi) V_{R1 union R2}|Psi>.

The script also reports the normalized ratio suggested by the TQFT derivation,

    T(phi) = <W_R1(phi)^dag S_13 W_R1(phi) V_{R1 union R2}|Psi>
             / <W_R1(phi)^dag S_13 W_R1(phi)|Psi>.

The expected answer for the lowest band at flux 1/q is C = +1 for q > 2, up
to the orientation convention chosen for the magnetic field and y coordinate.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Regions:
    r1: np.ndarray
    r2: np.ndarray
    r3: np.ndarray


def site(x: int, y: int, ly: int) -> int:
    return x * ly + y


def coords(index: int, ly: int) -> tuple[int, int]:
    return divmod(index, ly)


def hofstadter_hamiltonian(lx: int, ly: int, flux: float, pbc_x: bool = True) -> np.ndarray:
    """Square-lattice Hofstadter model in Landau gauge.

    Hopping along x has amplitude 1.  Hopping along y from (x,y) to
    (x,y+1) has Peierls phase exp(i * flux * x).  The y direction is always
    periodic.  The x direction is periodic by default; for this gauge that is
    consistent when lx * flux is a multiple of 2*pi.
    """
    n = lx * ly
    h = np.zeros((n, n), dtype=np.complex128)

    for x in range(lx):
        for y in range(ly):
            i = site(x, y, ly)

            if pbc_x or x + 1 < lx:
                xp = (x + 1) % lx
                j = site(xp, y, ly)
                h[i, j] += 1.0
                h[j, i] += 1.0

            yp = (y + 1) % ly
            j = site(x, yp, ly)
            amp = np.exp(1j * flux * x)
            h[i, j] += amp
            h[j, i] += amp.conjugate()

    return h


def occupied_orbitals(h: np.ndarray, nocc: int) -> tuple[np.ndarray, np.ndarray]:
    evals, evecs = np.linalg.eigh(h)
    return evals, evecs[:, :nocc]


def make_strip_regions(lx: int, ly: int, width: int, gap: int) -> Regions:
    """Three cylindrical strips wrapping the y cycle.

    R1 and R3 have equal x width and are separated by R2.  The strips are
    placed away from the x-boundary, although the default Hamiltonian is a
    torus.
    """
    total_width = 2 * width + gap
    if total_width > lx:
        raise ValueError("Need 2 * width + gap <= lx.")

    x0 = (lx - total_width) // 2
    r1_x = range(x0, x0 + width)
    r2_x = range(x0 + width, x0 + width + gap)
    r3_x = range(x0 + width + gap, x0 + 2 * width + gap)

    def strip(xs: range) -> np.ndarray:
        return np.array([site(x, y, ly) for x in xs for y in range(ly)], dtype=np.int64)

    return Regions(r1=strip(r1_x), r2=strip(r2_x), r3=strip(r3_x))


def diagonal_phase(lx: int, ly: int, indices: np.ndarray, phases: np.ndarray) -> np.ndarray:
    d = np.ones(lx * ly, dtype=np.complex128)
    d[indices] = phases
    return d


def swap_permutation(lx: int, ly: int, r1: np.ndarray, r3: np.ndarray) -> np.ndarray:
    if len(r1) != len(r3):
        raise ValueError("R1 and R3 must have the same number of sites.")

    perm = np.arange(lx * ly)
    for a, b in zip(r1, r3):
        perm[a] = b
        perm[b] = a
    return perm


def apply_diag_to_rows(mat: np.ndarray, diag: np.ndarray) -> np.ndarray:
    return diag[:, None] * mat


def apply_diag_to_cols(mat: np.ndarray, diag: np.ndarray) -> np.ndarray:
    return mat * diag[None, :]


def one_body_u(
    lx: int,
    ly: int,
    regions: Regions,
    phi: float,
    include_v: bool,
) -> np.ndarray:
    """Build u = W^dag S W V or u0 = W^dag S W."""
    n = lx * ly
    w = diagonal_phase(lx, ly, regions.r1, np.exp(1j * phi) * np.ones(len(regions.r1)))

    r12 = np.concatenate([regions.r1, regions.r2])
    v_phase = np.ones(n, dtype=np.complex128)
    if include_v:
        for i in r12:
            _, y = coords(int(i), ly)
            v_phase[i] = np.exp(1j * 2.0 * np.pi * y / ly)

    perm = swap_permutation(lx, ly, regions.r1, regions.r3)
    s = np.eye(n, dtype=np.complex128)[perm, :]

    u = apply_diag_to_rows(s, w.conjugate())
    u = apply_diag_to_cols(u, w * v_phase)
    return u


def support_one_body_u(ly: int, regions: Regions, phi: float, include_v: bool) -> np.ndarray:
    """One-body diagnostic matrix restricted to R1 union R2 union R3."""
    support = np.concatenate([regions.r1, regions.r2, regions.r3])
    local = {int(global_i): local_i for local_i, global_i in enumerate(support)}
    n = len(support)

    perm = np.arange(n)
    for a, b in zip(regions.r1, regions.r3):
        ia = local[int(a)]
        ib = local[int(b)]
        perm[ia] = ib
        perm[ib] = ia

    s = np.eye(n, dtype=np.complex128)[perm, :]

    w = np.ones(n, dtype=np.complex128)
    for i in regions.r1:
        w[local[int(i)]] = np.exp(1j * phi)

    v = np.ones(n, dtype=np.complex128)
    if include_v:
        for i in np.concatenate([regions.r1, regions.r2]):
            _, y = coords(int(i), ly)
            v[local[int(i)]] = np.exp(1j * 2.0 * np.pi * y / ly)

    return apply_diag_to_rows(s, w.conjugate()) * (w * v)[None, :]


def slater_expectation(q: np.ndarray, u: np.ndarray) -> complex:
    m = q.conjugate().T @ u @ q
    sign, logabs = np.linalg.slogdet(m)
    return sign * np.exp(logabs)


def correlation_expectation(corr: np.ndarray, u: np.ndarray, support: np.ndarray) -> complex:
    """Compute <U(u)> from the correlation matrix restricted to support.

    Since u is the identity outside `support`, the full determinant

        det(I - C + u C) = det(I + (u - I) C)

    reduces to

        det(I_support + (u_support - I_support) C_support).
    """
    u_s = u[np.ix_(support, support)]
    c_s = corr[np.ix_(support, support)]
    m = np.eye(len(support), dtype=np.complex128) + (u_s - np.eye(len(support))) @ c_s
    sign, logabs = np.linalg.slogdet(m)
    return sign * np.exp(logabs)


def support_correlation_expectation(corr_s: np.ndarray, u_s: np.ndarray) -> complex:
    m = np.eye(len(corr_s), dtype=np.complex128) + (u_s - np.eye(len(corr_s))) @ corr_s
    sign, logabs = np.linalg.slogdet(m)
    return sign * np.exp(logabs)


def diagnostic_values(
    q: np.ndarray,
    lx: int,
    ly: int,
    regions: Regions,
    phis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    numerator = np.empty(len(phis), dtype=np.complex128)
    denominator = np.empty(len(phis), dtype=np.complex128)
    ratio = np.empty(len(phis), dtype=np.complex128)

    for k, phi in enumerate(phis):
        u_num = one_body_u(lx, ly, regions, phi, include_v=True)
        u_den = one_body_u(lx, ly, regions, phi, include_v=False)
        numerator[k] = slater_expectation(q, u_num)
        denominator[k] = slater_expectation(q, u_den)
        ratio[k] = numerator[k] / denominator[k]

    return numerator, denominator, ratio


def diagnostic_values_from_corr(
    corr: np.ndarray,
    lx: int,
    ly: int,
    regions: Regions,
    phis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _ = lx
    support = np.concatenate([regions.r1, regions.r2, regions.r3])
    corr_s = corr[np.ix_(support, support)]
    numerator = np.empty(len(phis), dtype=np.complex128)
    denominator = np.empty(len(phis), dtype=np.complex128)
    ratio = np.empty(len(phis), dtype=np.complex128)

    for k, phi in enumerate(phis):
        u_num = support_one_body_u(ly, regions, phi, include_v=True)
        u_den = support_one_body_u(ly, regions, phi, include_v=False)
        numerator[k] = support_correlation_expectation(corr_s, u_num)
        denominator[k] = support_correlation_expectation(corr_s, u_den)
        ratio[k] = numerator[k] / denominator[k]

    return numerator, denominator, ratio


def winding(values: np.ndarray) -> tuple[float, np.ndarray]:
    phase = np.unwrap(np.angle(values))
    return (phase[-1] - phase[0]) / (2.0 * np.pi), phase


def phase_derivative(phis: np.ndarray, phase: np.ndarray) -> np.ndarray:
    return np.gradient(phase, phis, edge_order=2)


def select_observable(
    name: str,
    numerator: np.ndarray,
    denominator: np.ndarray,
    ratio: np.ndarray,
    phase_num: np.ndarray,
    phase_den: np.ndarray,
    phase_ratio: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if name == "numerator":
        return numerator, phase_num
    if name == "denominator":
        return denominator, phase_den
    if name == "ratio":
        return ratio, phase_ratio
    raise ValueError(f"Unknown observable {name}.")


def save_phase_derivative_plot(
    path: str,
    phis: np.ndarray,
    derivative: np.ndarray,
    winding_value: float,
    observable: str,
    lx: int,
    ly: int,
    q: int,
) -> None:
    import matplotlib.pyplot as plt

    ensure_parent_dir(path)
    fig, ax = plt.subplots(figsize=(6.0, 4.0), constrained_layout=True)
    ax.plot(phis, derivative, marker="o", markersize=2.5, linewidth=1.2)
    ax.axhline(winding_value, color="black", linestyle="--", linewidth=1.0, alpha=0.6)
    ax.set_xlabel(r"$\phi$")
    ax.set_ylabel(r"$\partial_\phi \arg T(\phi)$")
    ax.set_title(f"{observable}, flux=2*pi/{q}, Lx={lx}, Ly={ly}")
    ax.set_xlim(float(phis[0]), float(phis[-1]))
    ax.grid(True, alpha=0.25)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def ensure_parent_dir(path: str) -> None:
    parent = Path(path).expanduser().parent
    if str(parent) not in ("", "."):
        parent.mkdir(parents=True, exist_ok=True)


def band_gap_report(evals: np.ndarray, nocc: int) -> str:
    return (
        f"E_{{occ max}}={evals[nocc - 1]: .8f}, "
        f"E_{{unocc min}}={evals[nocc]: .8f}, "
        f"gap={evals[nocc] - evals[nocc - 1]: .8f}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lx", type=int, default=24, help="number of sites in x")
    parser.add_argument("--ly", type=int, default=8, help="number of sites in y")
    parser.add_argument("--q", type=int, default=8, help="flux denominator: flux = 2*pi/q")
    parser.add_argument(
        "--filled-bands",
        type=int,
        default=1,
        help="number of lowest Hofstadter bands to fill",
    )
    parser.add_argument("--width", type=int, default=4, help="x-width of R1 and R3")
    parser.add_argument("--gap", type=int, default=4, help="x-width of R2")
    parser.add_argument("--nphi", type=int, default=41, help="number of phi samples")
    parser.add_argument(
        "--open-x",
        action="store_true",
        help="use open x boundary instead of the default torus",
    )
    parser.add_argument(
        "--save",
        default="data/single_copy_results.npz",
        help="path for NumPy output arrays; use 'none' to disable",
    )
    parser.add_argument(
        "--method",
        choices=("orbitals", "corr", "both"),
        default="orbitals",
        help="determinant formula to use",
    )
    parser.add_argument(
        "--plot",
        default="none",
        help="PNG path for plotting d arg(T) / d phi; use 'none' to disable",
    )
    parser.add_argument(
        "--plot-observable",
        choices=("numerator", "denominator", "ratio"),
        default="ratio",
        help="which complex diagnostic to use in the derivative plot",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    flux = 2.0 * np.pi / args.q
    nsites = args.lx * args.ly
    nocc = args.filled_bands * nsites // args.q

    if nsites % args.q != 0:
        raise ValueError("Choose lx * ly divisible by q.")
    if not (1 <= args.filled_bands < args.q):
        raise ValueError("--filled-bands must be between 1 and q-1.")
    if (not args.open_x) and (args.lx % args.q != 0):
        raise ValueError("Periodic x in this gauge needs lx divisible by q.")

    h = hofstadter_hamiltonian(args.lx, args.ly, flux, pbc_x=not args.open_x)
    evals, q = occupied_orbitals(h, nocc)
    regions = make_strip_regions(args.lx, args.ly, args.width, args.gap)
    phis = np.linspace(0.0, 2.0 * np.pi, args.nphi)

    corr = q @ q.conjugate().T

    if args.method == "corr":
        numerator, denominator, ratio = diagnostic_values_from_corr(
            corr, args.lx, args.ly, regions, phis
        )
    else:
        numerator, denominator, ratio = diagnostic_values(q, args.lx, args.ly, regions, phis)

    if args.method == "both":
        numerator_c, denominator_c, ratio_c = diagnostic_values_from_corr(
            corr, args.lx, args.ly, regions, phis
        )
        max_err_num = np.max(np.abs(numerator - numerator_c))
        max_err_den = np.max(np.abs(denominator - denominator_c))
        max_err_ratio = np.max(np.abs(ratio - ratio_c))
    else:
        max_err_num = max_err_den = max_err_ratio = np.nan

    c_num, phase_num = winding(numerator)
    c_den, phase_den = winding(denominator)
    c_ratio, phase_ratio = winding(ratio)
    windings = {
        "numerator": c_num,
        "denominator": c_den,
        "ratio": c_ratio,
    }

    print("Hofstadter single-copy diagnostic")
    print(f"flux = 2*pi/{args.q}, lattice = {args.lx} x {args.ly}, nocc = {nocc}")
    print(f"boundary x = {'open' if args.open_x else 'periodic'}, boundary y = periodic")
    print(f"regions: |R1|={len(regions.r1)}, |R2|={len(regions.r2)}, |R3|={len(regions.r3)}")
    print(band_gap_report(evals, nocc))
    print()
    print(f"method              = {args.method}")
    print(f"winding Eq. (5)     = {c_num: .8f}")
    print(f"winding denominator = {c_den: .8f}")
    print(f"winding ratio       = {c_ratio: .8f}")
    print(f"min |numerator|     = {np.min(np.abs(numerator)): .3e}")
    print(f"min |denominator|   = {np.min(np.abs(denominator)): .3e}")
    print(f"min |ratio|         = {np.min(np.abs(ratio)): .3e}")
    if args.method == "both":
        print()
        print("orbitals-vs-correlation check")
        print(f"max |delta numerator|   = {max_err_num: .3e}")
        print(f"max |delta denominator| = {max_err_den: .3e}")
        print(f"max |delta ratio|       = {max_err_ratio: .3e}")

    values_plot, phase_plot = select_observable(
        args.plot_observable,
        numerator,
        denominator,
        ratio,
        phase_num,
        phase_den,
        phase_ratio,
    )
    derivative_plot = phase_derivative(phis, phase_plot)
    print()
    print(f"plot observable     = {args.plot_observable}")
    print(f"mean darg/dphi      = {np.trapezoid(derivative_plot, phis) / (2.0 * np.pi): .8f}")
    print(f"min/max darg/dphi   = {np.min(derivative_plot): .8f}, {np.max(derivative_plot): .8f}")

    if args.save.lower() != "none":
        ensure_parent_dir(args.save)
        np.savez(
            args.save,
            phis=phis,
            numerator=numerator,
            denominator=denominator,
            ratio=ratio,
            phase_numerator=phase_num,
            phase_denominator=phase_den,
            phase_ratio=phase_ratio,
            plot_observable=args.plot_observable,
            plot_values=values_plot,
            plot_phase=phase_plot,
            plot_phase_derivative=derivative_plot,
            evals=evals,
            r1=regions.r1,
            r2=regions.r2,
            r3=regions.r3,
            lx=args.lx,
            ly=args.ly,
            flux=flux,
            q=args.q,
            filled_bands=args.filled_bands,
            nocc=nocc,
        )
        print(f"saved arrays to {args.save}")

    if args.plot.lower() != "none":
        save_phase_derivative_plot(
            args.plot,
            phis,
            derivative_plot,
            windings[args.plot_observable],
            args.plot_observable,
            args.lx,
            args.ly,
            args.q,
        )
        print(f"saved phase-derivative plot to {args.plot}")


if __name__ == "__main__":
    main()
