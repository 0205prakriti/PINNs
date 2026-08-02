"""

  ASSIGNMENT 001 — Problem 2


  Compute the 3-D Laplacian  ∇²f = ∂²f/∂x² + ∂²f/∂y² + ∂²f/∂z²
  by constructing it manually using FINITE DIFFERENCES.

  The second derivative is approximated as:
      ∂²f/∂x² ≈ [f(x+h,y,z) - 2f(x,y,z) + f(x-h,y,z)] / h²
  Same for y and z. Sum all three → Laplacian.

  No autograd is used. We build the operator ourselves.

"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")


# ── Reproducibility 
def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)


# ── Laplacian via Finite Differences 
def laplacian_3d(f_func, xyz: torch.Tensor, h: float = 1e-4) -> torch.Tensor:
    """
    Construct the Laplacian operator using the central finite difference formula.

    For each variable v ∈ {x, y, z}:
        ∂²f/∂v² ≈ [f(v+h) - 2f(v) + f(v-h)] / h²

    Then:  ∇²f = ∂²f/∂x² + ∂²f/∂y² + ∂²f/∂z²

    Parameters
    
    f_func : callable  —  f(x, y, z) using numpy or torch ops
    xyz    : torch.Tensor, shape (N, 3)
    h      : step size for finite difference (smaller = more accurate,
             but too small causes floating point errors)

    Returns
   
    lap : torch.Tensor, shape (N,)
    """
    x = xyz[:, 0]   # shape (N,)
    y = xyz[:, 1]
    z = xyz[:, 2]

    # ── Central value f(x, y, z) 
    f0 = f_func(x, y, z)

    # ── Second derivative w.r.t. x 
    # Shift x by +h and -h, keep y and z the same
    f_xp = f_func(x + h, y, z)   # f(x+h, y, z)
    f_xm = f_func(x - h, y, z)   # f(x-h, y, z)
    d2f_dx2 = (f_xp - 2 * f0 + f_xm) / (h ** 2)

    # ── Second derivative w.r.t. y 
    f_yp = f_func(x, y + h, z)   # f(x, y+h, z)
    f_ym = f_func(x, y - h, z)   # f(x, y-h, z)
    d2f_dy2 = (f_yp - 2 * f0 + f_ym) / (h ** 2)

    # ── Second derivative w.r.t. z 
    f_zp = f_func(x, y, z + h)   # f(x, y, z+h)
    f_zm = f_func(x, y, z - h)   # f(x, y, z-h)
    d2f_dz2 = (f_zp - 2 * f0 + f_zm) / (h ** 2)

    # ── Laplacian = sum of all three second derivatives 
    return d2f_dx2 + d2f_dy2 + d2f_dz2


# ── Test functions (plain PyTorch, no autograd needed) 
def f_a(x, y, z):
    """f = sqrt(xy + z)"""
    return torch.sqrt(x * y + z)

def f_b(x, y, z):
    """f = sqrt(3x² + y² + 5z²)"""
    return torch.sqrt(3 * x**2 + y**2 + 5 * z**2)

def f_c(x, y, z):
    """f = x^7 * y^5  →  analytical ∇²f = 42x^5y^5 + 20x^7y^3"""
    return x**7 * y**5

def f_d(x, y, z):
    """f = 1/sqrt(x²+y²+z²)  →  analytical ∇²f = 0 (for r ≠ 0)"""
    return 1.0 / torch.sqrt(x**2 + y**2 + z**2)


# ── Analytical formulas (for verification) 
def lap_c_analytical(x, y):
    """∇²(x^7 y^5) = 42x^5y^5 + 20x^7y^3"""
    return 42 * x**5 * y**5 + 20 * x**7 * y**3

def lap_d_analytical(x, y, z):
    """∇²(1/r) = 0"""
    return torch.zeros_like(x)


# ── Plotting 
def plot_laplacians(results: dict, xyz_np: np.ndarray):
    """Bar chart of Laplacian values at each test point for all functions."""
    n_funcs = len(results)
    fig, axes = plt.subplots(1, n_funcs, figsize=(5 * n_funcs, 4))
    fig.suptitle("Problem 2 — Laplacian via Finite Differences\n"
                 "(each bar = one test point)",
                 fontsize=13, fontweight="bold")

    colours = ["steelblue", "crimson", "darkorange", "seagreen"]
    point_labels = [f"P{i+1}" for i in range(xyz_np.shape[0])]

    for ax, (name, values), colour in zip(axes, results.items(), colours):
        vals = values.numpy()
        bars = ax.bar(point_labels, vals, color=colour, alpha=0.8, edgecolor="black")
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(name, fontsize=9, fontweight="bold")
        ax.set_xlabel("Test Point")
        ax.set_ylabel("∇²f")
        ax.tick_params(axis="x", labelsize=7)

        # Label each bar with its value
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01 * (max(abs(vals)) or 1),
                    f"{val:.3f}", ha="center", va="bottom", fontsize=6)

    plt.tight_layout()
    plt.savefig("problem2_results.png", dpi=120, bbox_inches="tight")
    plt.show()
    print("  ✓ Plot saved → problem2_results.png")


# ── Main 
def main():
    print("=" * 60)
    print("  PROBLEM 2 — 3D Laplacian via Finite Differences")
    print("=" * 60)

    set_seed(0)

    N = 10
    xyz_np = np.random.uniform(0.5, 2.0, size=(N, 3)).astype(np.float32)
    xyz    = torch.tensor(xyz_np)   # no requires_grad needed — no autograd!

    functions = {
        "f_a: √(xy+z)"      : f_a,
        "f_b: √(3x²+y²+5z²)": f_b,
        "f_c: x⁷y⁵"         : f_c,
        "f_d: 1/√(x²+y²+z²)": f_d,
    }

    all_results = {}

    for name, func in functions.items():
        lap = laplacian_3d(func, xyz)
        all_results[name] = lap

        print(f"\n  {name}")
        print(f"  {'─'*50}")
        print(f"  Laplacian at first 5 points:")
        for i in range(min(5, N)):
            pt  = xyz_np[i]
            val = lap[i].item()
            print(f"    ({pt[0]:.3f}, {pt[1]:.3f}, {pt[2]:.3f})  →  ∇²f = {val:.6f}")

    # ── Verification 1: f_d = 1/r → ∇²f should be 0 
    lap_d = laplacian_3d(f_d, xyz)
    print(f"\n  ✓ Verification — ∇²(1/r) should be 0 everywhere:")
    print(f"    Max |∇²f_d| = {lap_d.abs().max().item():.2e}  (near zero)")

    # ── Verification 2: f_c = x^7*y^5 → compare with analytical formula 
    lap_c_fd = laplacian_3d(f_c, xyz)
    x_t = xyz[:, 0]
    y_t = xyz[:, 1]
    lap_c_exact = lap_c_analytical(x_t, y_t)
    max_diff = (lap_c_fd - lap_c_exact).abs().max().item()
    print(f"\n  ✓ Verification — f_c = x^7*y^5:")
    print(f"    Analytical formula: ∇²f = 42x^5y^5 + 20x^7y^3")
    print(f"    Max |finite_diff - analytical| = {max_diff:.2e}  (near zero)")

    # ── Verification 3: effect of step size h
    print(f"\n  ✓ Effect of step size h on accuracy (f_c at point 0):")
    x0 = xyz[0:1, 0]
    y0 = xyz[0:1, 1]
    z0 = xyz[0:1, 2]
    exact_val = lap_c_analytical(x0, y0).item()
    print(f"    Analytical value = {exact_val:.6f}")
    for h in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]:
        lap_h = laplacian_3d(f_c, xyz[0:1], h=h)[0].item()
        print(f"    h={h:.0e}  →  ∇²f = {lap_h:.6f}  "
              f"(error = {abs(lap_h - exact_val):.2e})")

    # ── Plot 
    plot_laplacians(all_results, xyz_np)

    print("\n  ✓ Problem 2 complete.")


if __name__ == "__main__":
    main()