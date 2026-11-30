# Physics-Informed Neural Networks (PINNs) in PyTorch

From-scratch PyTorch implementations of physics-informed neural networks for partial differential equations, plus the function-approximation experiments that lead up to them. No DeepXDE or other PINN library: derivatives come straight from `torch.autograd`.

## What's inside

| File | Problem | Method |
|---|---|---|
| `four.py` | 1D heat equation with a source term, exact solution `u = e^{-t} sin(πx)` | Standard PINN (4 hidden layers, tanh), PDE + initial + boundary losses |
| `RAD.py` | Same heat equation | PINN with **RAD** (residual-based adaptive distribution) sampling: collocation points are resampled where the PDE residual is largest |
| `allen cahn pinn rad.py` | 1D Allen-Cahn equation (`u_t = 1e-4 u_xx − 5(u³ − u)`, periodic BCs), the standard stiff PINN benchmark | PINN with RAD sampling, which helps around the sharp moving interface |
| `one.py` | Fit a piecewise oscillatory function | Small MLPs, tanh vs ReLU, 40 vs 80 points, equispaced vs random sampling |
| `two.py` | 3D Laplacian | Built by hand with finite differences (no autograd), as a reference for the autograd version |
| `three.py` | Fit an oscillatory function | Shallow vs deep networks across widths 10–1000, 10 seeds each, mean ± std relative L2 error, and a small-data (20 points) comparison |
| `exp1.ipynb` | Notebook version of the experiments | — |

## Lagging heat transport: DWE and phase-lagging equations → [`dwe_ple/`](dwe_ple/)

Research code for two non-Fourier heat transport models (Su & Dai 2006):
- **The damped wave equation (DWE)**
- **The phase-lagging equation (PLE)**, a delay PDE, with and without a source term

Both are solved at three lag values with hard-constrained PINNs, RAD sampling and Adam → L-BFGS training. Five networks are compared on the same pipeline: Tanh MLP, SIREN, RepNN, a Tanh + KAN hybrid and KAN-only.

**Results so far:**
- Tanh and RepNN reach relative L2 errors of about 2e-5 to 2e-4.
- The Hybrid gets close to Tanh with 13× fewer parameters.
- Each result comes from a single seed, and the networks are not parameter-matched.

See [`dwe_ple/README.md`](dwe_ple/README.md) for the equations, the full result tables and these caveats.

## How a PINN is trained here

1. The network takes `(x, t)` and outputs `u(x, t)`.
2. `torch.autograd.grad` gives `u_t`, `u_x` and `u_xx` at collocation points.
3. The loss adds the PDE residual, the initial-condition error and the boundary-condition error.
4. Accuracy is reported as relative L2 error against the exact solution (heat) or a reference solution (Allen-Cahn).

## Run

```bash
pip install torch numpy matplotlib
python four.py                      # baseline heat-equation PINN
python RAD.py                       # heat equation with adaptive sampling
python "allen cahn pinn rad.py"     # Allen-Cahn with adaptive sampling
```

A GPU helps for Allen-Cahn; the heat-equation scripts run on a laptop CPU.

## References

- M. Raissi, P. Perdikaris, G. E. Karniadakis. *Physics-informed neural networks.* Journal of Computational Physics, 2019.
- C. Wu et al. *A comprehensive study of non-adaptive and residual-based adaptive sampling for physics-informed neural networks.* arXiv:2207.10289.

Part of my undergraduate research in scientific machine learning at Texas State University.
