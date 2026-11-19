# Canonical Purification Chern Indicator

Monte Carlo simulations of the canonical purification of a Hofstadter Chern
insulator subject to flagged on-site occupation dephasing. The ground state is
a Slater determinant. Each site is measured with probability `p`, and the
measurement record labels the trajectory. The estimators combine Slater
overlaps with Born-probability weights for the original and transformed records.

## Setup

From the repository root, install the dependencies in a Python environment.
The examples were tested with Python 3.11. NumPy is used for the simulations
and Matplotlib is used for plotting.

```sh
python -m pip install -r requirements.txt
```

## Winding of the swap diagnostic

```sh
python sample_flagged_dephasing.py --p 0.1 --nsample 100 --nphi 17 --seed 1 --save data/winding.npz --plot data/winding.png
```

This runs a `24 x 8` Hofstadter lattice at flux `2*pi/4` with its lowest band
filled. The script reports the winding of `T(phi) = N(phi) / D(phi)` over
`phi` from `0` to `2*pi` as `winding ratio`. This example returned `+1`.
The `.npz` file contains the complex ratio, its unwrapped phase and phase
derivative, and the numerator and denominator samples and standard errors.

Set `--p 0` for a clean-limit check. The default `fast` measurement update
uses rank-one and Householder updates. Use `--measurement-update reference`
to reproduce the earlier QR/SVD update. For convergence checks, compare
results across seeds, sample counts and phase-grid resolutions, and inspect
the reported minimum overlap magnitudes alongside the sampling errors.

## Spin-Hall partial translation

```sh
python sample_spin_hall_flagged.py --lx 10 --ly 15 --measurement-rate 0.1 --nsample 16 --seed 1 --save data/spin_hall.npz
python scan_spin_hall_flagged_rates.py --lx 10 --ly 15 --nsample 4 --seed 1 --save data/spin_hall_sweep.npz
```

The spin-Hall scripts use an open-x, antiperiodic-y Hofstadter cylinder with
opposite fluxes in the two copies. They report the complex partial-translation
expectation and its phase uncertainty. In the default `n=3` convention, the
phase is divided by `2*pi/3`, with both sign conventions reported by the
single-rate script and saved by the scan. The scan covers rates `0.1` through
`0.9` in steps of `0.1`. These small runs exercise the estimator and file output.

## Baseline checks

```sh
python verify_single_copy.py --q 4 --method both --save none
python verify_higher_hall_orbitals.py --lx 10 --cases 3:15 --save none --plot none
```

`verify_single_copy.py` compares the occupied-orbital and correlation-matrix
implementations of the clean single-copy winding diagnostic. The partial
translation helper in `verify_higher_hall_orbitals.py` also runs a clean
orbital-overlap check. Each simulation script supports `--help` for geometry,
sampling and output options. Use `--save none` to suppress array output.

## Code and method references

The simulation scripts come from the local `measurement_chern_hofstadter_py`
project. `sample_flagged_dephasing.py` is the updated implementation of the
winding estimator previously bundled as `canonical_purification_chern_indicator.py`.

- The single-copy winding diagnostic follows Dehghani et al. [Extraction of many-body Chern number from a single wave function](https://arxiv.org/abs/2005.13677).
- The clean partial-translation diagnostic is based on Kobayashi et al. [Higher Hall conductivity from a single wave function](https://arxiv.org/abs/2404.10814).
