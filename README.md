# GPU phase-field solver for hydrogen-assisted mixed-mode fracture

> **Status: submitted.** This repository contains the complete finite element solver that generated all reference simulations of the manuscript below. The solver is released in full; the surrogate model, datasets and figure scripts are not part of this repository.

Manuscript:

> P. Zhang, R. Zhang, K. Tang. *Crack-aware operator learning with kinematic coordinates for mixed-mode hydrogen-assisted phase-field fracture*. Submitted to Applied Mathematical Modelling.

The solver computes coupled hydrogen-assisted phase-field fracture of an edge-notched plate under mixed-mode loading. It is written in JAX, runs matrix-free on one NVIDIA GPU in double precision, and was frozen before the dataset was generated; the code in `solver/` is the production version, with comments translated to English and no change to the executable code.

## Model

- Small-strain plane-strain elasticity with the hybrid AT2 phase-field formulation (tensile volumetric and deviatoric energy drive the damage; history field H keeps d irreversible).
- Quasi-steady stress-assisted hydrogen diffusion, `J = -D (grad c - V_H/(R T) c grad sigma_h)`, `div J = 0`.
- Hydrogen-dependent toughness `Gc(c) = Gc0 (1 - chi theta)` with Langmuir-McLean coverage `theta = c / (c + exp(-dg_b / (R T)))`.
- Geometry: 1 x 1 mm square plate, horizontal edge notch of depth `a` and width `2 l` at mid-height, uniform 384 x 384 Q4 mesh.
- Boundary conditions: bottom edge clamped; top edge displaced by `s (gamma, 1)`; lateral edges free; `c = c0 c_b` on the initial notch faces (`c_b = 5.5e-6` per wppm, clipped to `[0, 4 c_b]`); zero hydrogen flux elsewhere.
- Staggered scheme with trial and commit states: displacement, hydrogen and damage are solved in turn until the relative change of all three fields is below `1e-4`; rejected steps are repeated with half the load increment.
- Linear solvers: preconditioned conjugate gradients with a geometric multigrid V-cycle for displacement and damage; BiCGStab with restart and a restarted GMRES fallback for the unsymmetric hydrogen problem.
- The run stops at the first accepted step at which the damage has crossed the plate. Runs whose crack initiates at a plate corner instead of the notch tip are flagged and not accepted.

| Symbol | Quantity | Value |
|---|---|---|
| E | Young's modulus | 210 000 MPa |
| nu | Poisson's ratio | 0.3 |
| Gc0 | hydrogen-free toughness | 2.7 N/mm |
| l | phase-field length | 0.01 mm |
| kappa | residual stiffness | 1e-5 |
| V_H | partial molar volume | 2000 mm^3/mol |
| T | temperature | 300 K |
| dg_b | binding energy | 30 000 J/mol |
| chi | hydrogen damage coefficient | 0.89 |

All physical constants, tolerances and the load-stepping rule are fixed in the code. The three inputs are the notch depth `a`, the hydrogen concentration `c0` and the shear-to-tension ratio `gamma`.

## Contents

| Path | Purpose |
|---|---|
| `run_case.py` | Command-line driver: one `(a, c0, gamma)` case, writes force history, scalars and 33 exported field frames |
| `verify.py` | Re-runs reference cases and compares the accepted-step load histories |
| `reference/reference_cases.json` | Load histories of six reference cases computed with the frozen solver |
| `solver/d03_run.py` | Production driver: oblique-notch geometry, mixed-mode loading, adaptive load stepping, stop criteria |
| `solver/d03_kernels.py`, `solver/d01c_kernels.py` | Q4 element kernels for elasticity, damage and hydrogen; boundary conditions and masks |
| `solver/d03_stagger.py`, `solver/d01f_run.py`, `solver/d01e_run.py` | Device-side staggered iteration, trial/commit states and step acceptance |
| `solver/d01e_counted.py`, `solver/d05_gmres.py` | Counted CG/BiCGStab with restart, restarted GMRES fallback |
| `solver/d01e_mg.py`, `solver/d01e_mg_kernels.py`, `solver/d01f_kernels.py` | Geometric multigrid preconditioner |
| `solver/d01f_export.py` | 3 x 3 block averaging to 128 x 128 cells and the 33-frame export |
| `solver/d02b_crack_guard.py` | Crack initiation guard and boundary-contact classification |
| other `solver/*.py` | Diagnostics imported by the driver (contours, crack path, mirror and perturbation checks, Peclet number) |

## Requirements

Linux (or WSL2 on Windows), Python 3.12, an NVIDIA GPU with FP64 support and a CUDA 13 capable driver. The tested package versions are listed in `requirements.txt`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python run_case.py --a 0.5 --wppm 0.6 --gamma 1.0 --out results/a0.5_c0.6_g1.0.npz
```

One case takes about 1.5 to 11 minutes on an RTX 4070 Ti (mean about 5 minutes), depending on the number of accepted load steps (about 110 to 210). The output `.npz` contains

- `summary`: JSON string with the outcome, critical displacement `s_c`, peak load `s_peak`, maximum force `F_max` and wall time;
- `s`, `Fx`, `Fy`, `iterations`: accepted-step load history (reaction forces per unit thickness on the top edge);
- `fields`: array `(33, 4, 128, 128)` with channels `ux`, `uy`, `d` and `c / 5.5e-6`; frames 1-32 are uniformly spaced in `tau = s / s_c` up to the last accepted step before through-cracking, frame 33 is the terminal broken state;
- `tau`, `steps`: frame loads and per-step diagnostics.

## Verification

```bash
python verify.py --cases 1            # one case
python verify.py --cases 1 2 3 4 5 6  # all reference cases
```

`PASS` means identical accepted steps, loads and staggered iteration counts and a force difference below `1e-7` of the peak force. A different GPU model or driver may change floating-point rounding; `WARN` (force difference below `1e-5`) is then expected.

## Related work

The matrix-free JAX implementation follows P. Zhang, K. Tang, *A matrix-free JAX framework for GPU-accelerated phase-field fracture*, SSRN Preprint 7299918 (2026). The hydrogen model follows E. Martinez-Paneda, A. Golahmar, C.F. Niordson, Comput. Methods Appl. Mech. Eng. 342 (2018) 742-761, and the pure-tension plate follows H. Liu et al., Int. J. Hydrogen Energy 158 (2025) 150502.

## Citation

If you find this solver useful in your research, please cite:

```bibtex
@article{Zhang2026CADeepONet,
  title   = {Crack-aware operator learning with kinematic coordinates for mixed-mode hydrogen-assisted phase-field fracture},
  author  = {Zhang, Peng and Zhang, Ruizheng and Tang, Keke},
  journal = {Applied Mathematical Modelling},
  year    = {2026},
  note    = {Submitted}
}
```

## License

This project is released under the [MIT License](LICENSE).

## Contact

Keke Tang (kktang@tongji.edu.cn)
