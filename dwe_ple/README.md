# Lagging heat transport with PINNs: DWE and phase-lagging (PLE) equations

PINN solvers for two non-Fourier heat transport models from Su & Dai (2006, *Int. J. Heat Mass Transfer* 49), with five network architectures compared on the same training pipeline.

## Problems

On `x ∈ (0, 1)`, `t ∈ [0, 0.8]` with `u(0, t) = u(1, t) = 0`:

| Setting | Equation | Initial data |
|---|---|---|
| `dwe` | Damped wave (hyperbolic) equation: `τ0 u_tt + u_t = u_xx + e^{-t} sin(πx)` | `u(x,0) = sin(πx)`, `u_t(x,0) = 0` |
| `ple_src` | Phase-lagging equation with source: `u_t(x, t) = u_xx(x, t − τ0) + e^{-(t−τ0)} sin(πx)` | `u(x,t) = sin(πx)` for `t ∈ [−τ0, 0]` |
| `ple_nosrc` | Phase-lagging equation without source (same, source term removed) | same |

Each problem is solved for three lags, `τ0 = 0.001, 0.25, 0.5 × s_c`, where `s_c = 1/(4π²)` is the critical lag.

**Exact solutions** are used to measure the error:
- **DWE:** closed form. It is checked against a Radau integration of the modal ODE.
- **PLE:** the delay equation is solved with the method of steps, then checked against a numerical inverse Laplace transform. The two agree to about 1e-10.

## Method (`dwe_common.py`)

- **Hard constraints:** `u = sin(πx) + φ(t)·x(1−x)·net(x, t)`, so boundary and initial conditions hold exactly and the loss is the PDE residual only.
  - For the DWE's second initial condition, `φ = (1 − e^{−t/ℓ})²`, where `ℓ` is the initial-layer width.
- **PLE delay term:** the residual evaluates the network at the delayed time `max(t − τ0, 0)`.
- **Sampling:** collocation points cluster near `t = 0`, then are resampled with residual-based adaptive distribution (RAD).
- **Training:** Adam with cosine learning-rate decay, then 25 RAD rounds, then L-BFGS on a fixed RAD batch. Everything runs in float64.

## Networks

| Script | Network | Parameters |
|---|---|---|
| `dwe.py` | Tanh MLP, 6 × 64 (baseline) | 21,057 |
| `dwe_siren.py` | SIREN, same depth and width | 21,057 |
| `dwe_repnn.py` | RepNN tensor product: separate x and t subnetworks, Hadamard product | 41,921 |
| `dwe_hybrid.py` | Tanh hidden layers (2-32-32) + KAN output layer | 1,568 |
| `dwe_kan_only.py` | KAN layers throughout (2-32-32-1) | — |

## Results

Relative L2 error over `t ∈ [0, 0.8]` on a fixed test set of 5,000 points. Seed 0.

**DWE**

| Network | τ0 = 0.001 s_c | 0.25 s_c | 0.5 s_c |
|---|---|---|---|
| Tanh | 2.0e-4 | 1.8e-4 | 1.8e-4 |
| SIREN | 9.7e-4 | 8.3e-4 | 6.8e-4 |
| RepNN | 2.0e-4 | 4.0e-5 | 2.0e-5 |

**PLE with source**

| Network | τ0 = 0.001 s_c | 0.25 s_c | 0.5 s_c |
|---|---|---|---|
| Tanh | 5.2e-5 | 4.4e-5 | 5.2e-5 |
| SIREN | 8.9e-4 | 1.3e-3 | 1.5e-3 |
| RepNN | 2.0e-5 | 1.6e-5 | 1.7e-5 |
| Hybrid | 5.3e-5 | 8.7e-5 | 9.3e-5 |

**PLE without source**

| Network | τ0 = 0.001 s_c | 0.25 s_c | 0.5 s_c |
|---|---|---|---|
| Tanh | 3.1e-5 | 4.5e-5 | 4.1e-5 |
| SIREN | 1.1e-3 | 9.7e-4 | 1.8e-3 |
| Hybrid | 5.6e-5 | 8.7e-5 | 1.3e-4 |

Snapshot plots against the exact solution at `τ0 = 0.25 s_c` and the full JSON results are in [`results/`](results/).

### Reading these numbers

- **One seed each.** Differences smaller than the seed-to-seed spread are not meaningful.
- **Not parameter-matched.** The Hybrid reaches errors close to Tanh with about 13× fewer parameters, but the networks differ in size.
- **RepNN has a built-in advantage.** The exact solutions have the separable form `sin(πx)·T(t)`, which RepNN represents natively.
- **Still to run:** KAN-only (all problems), Hybrid on the DWE, and RepNN on the PLE without source.

## Run

```bash
pip install torch numpy scipy matplotlib mpmath
DWE_SEEDS=0 DWE_PROBLEM=ple_src python dwe.py      # problem: dwe | ple_src | ple_nosrc
DWE_SEEDS=0 DWE_PROBLEM=ple_src python dwe_repnn.py
DWE_PROBLEM=ple_src python dwe_compare.py          # table from the saved JSON files
```

- **Quick test:** `DWE_SMOKE=1` runs a very short budget. Its numbers are not meaningful.
- **Run time:** a full run takes about 40 minutes per network per problem on a Colab T4.
- **Output location:** results go to `DWE_SAVE_DIR` if set, otherwise to Google Drive if it's mounted, otherwise to the current folder.
