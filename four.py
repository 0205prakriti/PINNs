"""
=============================================================
  Heat Equation — Physics-Informed Neural Network (PINN)
=============================================================

  PDE:    u_t = u_xx + e^{-t} sin(πx)(1 + π²)
  Domain: 0 < x < 1,  0 < t < 1

  Initial condition:   u(x, 0) = sin(πx)
  Boundary conditions: u(0, t) = u(1, t) = 0
  Exact solution:      u(x, t) = e^{-t} sin(πx)

  METHOD: Physics-Informed Neural Network (PINN)
  -----------------------------------------------
  A neural network takes (x, t) as input and outputs u(x, t).
  It is trained to satisfy:
    1. The PDE at random interior points
    2. The initial condition at t=0
    3. The boundary conditions at x=0 and x=1

  Derivatives are computed via autograd (necessary for PINNs —
  we need gradients of the network output w.r.t. its inputs).

  ARCHITECTURE: 4 hidden layers
    Input(2) → Linear(2→64) → Tanh
             → Linear(64→64) → Tanh
             → Linear(64→64) → Tanh
             → Linear(64→64) → Tanh
             → Linear(64→1)  [output, no activation]

HOW TO RUN
----------
    pip install torch numpy matplotlib
    python heat_pinn.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")


# ── Reproducibility ───────────────────────────────────────────────────────────
def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

set_seed(42)


# ══════════════════════════════════════════════════════════════════════════════
#  NEURAL NETWORK — 4 hidden layers
# ══════════════════════════════════════════════════════════════════════════════

class PINN(nn.Module):
    """
    Physics-Informed Neural Network with 4 hidden layers.

    Input:  (x, t) — 2 values
    Output: u(x, t) — 1 value (predicted temperature)

    Architecture:
        Layer 1: Linear(2  → 64) + Tanh
        Layer 2: Linear(64 → 64) + Tanh
        Layer 3: Linear(64 → 64) + Tanh
        Layer 4: Linear(64 → 64) + Tanh
        Output:  Linear(64 → 1)  [no activation]
    """
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),    # Layer 1
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),  # Layer 2
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),  # Layer 3
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),  # Layer 4
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),    # Output layer
        )

    def forward(self, x, t):
        # Stack x and t into one input tensor of shape (N, 2)
        inp = torch.cat([x, t], dim=1)
        return self.net(inp)


# ══════════════════════════════════════════════════════════════════════════════
#  EXACT SOLUTION AND SOURCE TERM
# ══════════════════════════════════════════════════════════════════════════════

def u_exact(x, t):
    return torch.exp(-t) * torch.sin(np.pi * x)

def source_term(x, t):
    """f(x,t) = e^{-t} sin(πx) (1 + π²)"""
    return torch.exp(-t) * torch.sin(np.pi * x) * (1 + np.pi**2)


# ══════════════════════════════════════════════════════════════════════════════
#  LOSS FUNCTIONS
#
#  Total loss = PDE loss + Initial condition loss + Boundary loss
#
#  PDE loss:
#    Sample random (x,t) inside the domain.
#    Compute u_t and u_xx using autograd.
#    Penalize: |u_t - u_xx - source|²
#
#  Initial condition loss:
#    At t=0, u should equal sin(πx).
#    Penalize: |u(x,0) - sin(πx)|²
#
#  Boundary loss:
#    At x=0 and x=1, u should be 0.
#    Penalize: |u(0,t)|² + |u(1,t)|²
# ══════════════════════════════════════════════════════════════════════════════

def compute_pde_loss(model, x, t):
    """
    Compute how much the network violates the PDE:
        u_t - u_xx - source = 0
    """
    x.requires_grad_(True)
    t.requires_grad_(True)

    u = model(x, t)

    # ── First derivatives ─────────────────────────────────────────────────
    grads = torch.autograd.grad(
        u, [x, t],
        grad_outputs=torch.ones_like(u),
        create_graph=True
    )
    u_x = grads[0]   # ∂u/∂x
    u_t = grads[1]   # ∂u/∂t

    # ── Second derivative w.r.t. x ────────────────────────────────────────
    u_xx = torch.autograd.grad(
        u_x, x,
        grad_outputs=torch.ones_like(u_x),
        create_graph=True
    )[0]

    # ── PDE residual: u_t - u_xx - f(x,t) should be zero ─────────────────
    residual = u_t - u_xx - source_term(x, t)
    return torch.mean(residual ** 2)


def compute_ic_loss(model, x_ic):
    """
    Initial condition loss: u(x, 0) = sin(πx)
    """
    t_ic = torch.zeros_like(x_ic)
    u_pred = model(x_ic, t_ic)
    u_true = torch.sin(np.pi * x_ic)
    return torch.mean((u_pred - u_true) ** 2)


def compute_bc_loss(model, t_bc):
    """
    Boundary condition loss: u(0,t) = 0  and  u(1,t) = 0
    """
    x_left  = torch.zeros_like(t_bc)
    x_right = torch.ones_like(t_bc)

    u_left  = model(x_left,  t_bc)
    u_right = model(x_right, t_bc)

    return torch.mean(u_left ** 2) + torch.mean(u_right ** 2)


# ══════════════════════════════════════════════════════════════════════════════
#  TRAINING
# ══════════════════════════════════════════════════════════════════════════════

model     = PINN(hidden_dim=64)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# Weights for each loss component
w_pde = 1.0
w_ic  = 10.0   # higher weight → enforce IC more strictly
w_bc  = 10.0   # higher weight → enforce BC more strictly

epochs     = 10000
loss_log   = []

# Fixed collocation points (random points inside domain)
N_pde = 2000   # interior points for PDE loss
N_ic  = 200    # points along t=0 for IC loss
N_bc  = 200    # points along x=0 and x=1 for BC loss

print("=" * 60)
print("  Heat Equation — PINN with 4 Hidden Layers")
print("=" * 60)
print(f"\n  Architecture: Input(2) → 4×Linear(64)+Tanh → Output(1)")
print(f"  PDE points: {N_pde},  IC points: {N_ic},  BC points: {N_bc}")
print(f"  Training for {epochs} epochs ...\n")

for epoch in range(1, epochs + 1):
    model.train()
    optimizer.zero_grad()

    # ── Sample fresh collocation points each epoch ────────────────────────
    x_pde = torch.rand(N_pde, 1)                    # x ~ Uniform(0,1)
    t_pde = torch.rand(N_pde, 1)                    # t ~ Uniform(0,1)

    x_ic  = torch.rand(N_ic, 1)                     # x ~ Uniform(0,1), t=0
    t_bc  = torch.rand(N_bc, 1)                     # t ~ Uniform(0,1), x=0 or 1

    # ── Compute losses ────────────────────────────────────────────────────
    loss_pde = compute_pde_loss(model, x_pde, t_pde)
    loss_ic  = compute_ic_loss(model, x_ic)
    loss_bc  = compute_bc_loss(model, t_bc)

    loss = w_pde * loss_pde + w_ic * loss_ic + w_bc * loss_bc

    loss.backward()
    optimizer.step()

    loss_log.append(loss.item())

    if epoch % 1000 == 0:
        print(f"  Epoch {epoch:5d} | Total={loss.item():.2e} | "
              f"PDE={loss_pde.item():.2e} | "
              f"IC={loss_ic.item():.2e} | "
              f"BC={loss_bc.item():.2e}")

print("\n  Training complete.")


# ══════════════════════════════════════════════════════════════════════════════
#  EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

model.eval()

Nx, Nt = 100, 100
x_vals = torch.linspace(0, 1, Nx)
t_vals = torch.linspace(0, 1, Nt)
X, T   = torch.meshgrid(x_vals, t_vals, indexing="ij")

x_flat = X.reshape(-1, 1)
t_flat = T.reshape(-1, 1)

with torch.no_grad():
    u_pred_flat = model(x_flat, t_flat)

U_pred  = u_pred_flat.reshape(Nx, Nt).numpy()
U_exact = u_exact(X, T).numpy()
X_np    = X.numpy()
T_np    = T.numpy()

max_err = np.max(np.abs(U_pred - U_exact))
l2_err  = np.sqrt(np.mean((U_pred - U_exact)**2)) / np.sqrt(np.mean(U_exact**2))
print(f"\n  Max absolute error : {max_err:.4e}")
print(f"  Relative L2 error  : {l2_err:.4e}")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT 1 — Training loss curve
# ══════════════════════════════════════════════════════════════════════════════

plt.figure(figsize=(8, 4))
plt.semilogy(loss_log, color="steelblue", lw=1.5)
plt.xlabel("Epoch", fontsize=12)
plt.ylabel("Total Loss (log scale)", fontsize=12)
plt.title("PINN Training Loss", fontsize=13, fontweight="bold")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("heat_pinn_loss.png", dpi=120, bbox_inches="tight")
plt.show()
print("  ✓ Plot saved → heat_pinn_loss.png")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT 2 — Snapshots at t = 0, 0.25, 0.5, 0.75, 1.0
# ══════════════════════════════════════════════════════════════════════════════

save_times = [0.0, 0.25, 0.5, 0.75, 1.0]
colours    = ["steelblue", "darkorange", "seagreen", "crimson", "purple"]

fig, axes = plt.subplots(1, 5, figsize=(18, 4), sharey=True)
fig.suptitle("PINN — Predicted vs Exact at Several Times\n"
             r"$u_t = u_{xx} + e^{-t}\sin(\pi x)(1+\pi^2)$",
             fontsize=13, fontweight="bold")

x_plot = torch.linspace(0, 1, 200).unsqueeze(1)

for ax, ts, col in zip(axes, save_times, colours):
    t_plot = torch.full_like(x_plot, ts)
    with torch.no_grad():
        u_num = model(x_plot, t_plot).numpy()
    u_ex = np.exp(-ts) * np.sin(np.pi * x_plot.numpy())

    ax.plot(x_plot.numpy(), u_ex,  color="black", lw=2,   label="Exact")
    ax.plot(x_plot.numpy(), u_num, color=col,     lw=1.5,
            linestyle="--", label="PINN")
    ax.set_title(f"t = {ts:.2f}", fontsize=11, fontweight="bold")
    ax.set_xlabel("x")
    if ax == axes[0]:
        ax.set_ylabel("u(x, t)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("heat_pinn_snapshots.png", dpi=120, bbox_inches="tight")
plt.show()
print("  ✓ Plot saved → heat_pinn_snapshots.png")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT 3 — 2D heatmaps: predicted, exact, error
# ══════════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
fig.suptitle("PINN — Full Solution over Space and Time",
             fontsize=13, fontweight="bold")

im0 = axes[0].contourf(X_np, T_np, U_pred,  levels=50, cmap="hot")
axes[0].set_title("PINN Prediction")
axes[0].set_xlabel("x"); axes[0].set_ylabel("t")
plt.colorbar(im0, ax=axes[0])

im1 = axes[1].contourf(X_np, T_np, U_exact, levels=50, cmap="hot")
axes[1].set_title("Exact Solution")
axes[1].set_xlabel("x"); axes[1].set_ylabel("t")
plt.colorbar(im1, ax=axes[1])

im2 = axes[2].contourf(X_np, T_np, np.abs(U_pred - U_exact),
                        levels=50, cmap="Blues")
axes[2].set_title(f"Absolute Error (max={max_err:.1e})")
axes[2].set_xlabel("x"); axes[2].set_ylabel("t")
plt.colorbar(im2, ax=axes[2])

plt.tight_layout()
plt.savefig("heat_pinn_heatmap.png", dpi=120, bbox_inches="tight")
plt.show()
print("  ✓ Plot saved → heat_pinn_heatmap.png")

print("\n  ✓ PINN solution complete.")