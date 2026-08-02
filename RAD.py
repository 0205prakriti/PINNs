"""
Solve the 1D heat/diffusion equation with a Physics-Informed Neural Network (PINN),
using RAD (Residual-based Adaptive Distribution) sampling.

Pure PyTorch implementation -- no DeepXDE required.

PDE:
    u_t = u_xx + f(x, t),   x in (0, 1), t in (0, 1)

where f(x, t) = (pi^2 - 1) * exp(-t) * sin(pi * x)
so that the exact solution is:
    u(x, t) = exp(-t) * sin(pi * x)

Boundary / initial conditions:
    u(x, 0) = sin(pi * x)
    u(0, t) = u(1, t) = 0

Install requirements:
    pip install torch matplotlib numpy --break-system-packages
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(0)
np.random.seed(0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ---------------------------------------------------------------------
# 1. The neural network (the "robot arm" / guessing machine)
# ---------------------------------------------------------------------
class PINN(nn.Module):
    def __init__(self, num_hidden_layers=4, num_neurons=32):
        super().__init__()
        layers = [nn.Linear(2, num_neurons), nn.Tanh()]
        for _ in range(num_hidden_layers - 1):
            layers += [nn.Linear(num_neurons, num_neurons), nn.Tanh()]
        layers += [nn.Linear(num_neurons, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        # x, t: shape (N, 1) each
        inputs = torch.cat([x, t], dim=1)
        return self.net(inputs)


# ---------------------------------------------------------------------
# 2. The PDE residual ("how wrong is the guess at this point?")
# ---------------------------------------------------------------------
def pde_residual(model, x, t):
    x = x.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)

    u = model(x, t)

    # First derivatives
    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u),
                               create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u),
                               create_graph=True)[0]
    # Second derivative (curvature in space)
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x),
                                create_graph=True)[0]

    f = (np.pi ** 2 - 1) * torch.exp(-t) * torch.sin(np.pi * x)
    residual = u_t - u_xx - f
    return residual


# ---------------------------------------------------------------------
# 3. Exact solution (answer key, used for IC/BC values and final grading)
# ---------------------------------------------------------------------
def exact_solution(x, t):
    return np.exp(-t) * np.sin(np.pi * x)


# ---------------------------------------------------------------------
# 4. Build fixed boundary and initial condition points
# ---------------------------------------------------------------------
N_BC = 50   # points per boundary line
N_IC = 50   # points along t=0

# x = 0 and x = 1 boundaries, for t in [0,1] -> u = 0
t_bc = np.random.rand(N_BC, 1)
x0_bc = np.zeros_like(t_bc)
x1_bc = np.ones_like(t_bc)
X_bc = np.vstack([
    np.hstack([x0_bc, t_bc]),
    np.hstack([x1_bc, t_bc]),
])
U_bc = np.zeros((X_bc.shape[0], 1))

# t = 0, for x in [0,1] -> u = sin(pi x)
x_ic = np.random.rand(N_IC, 1)
t_ic = np.zeros_like(x_ic)
X_ic = np.hstack([x_ic, t_ic])
U_ic = np.sin(np.pi * x_ic)

# Combine BC + IC into one supervised "boundary" set
X_boundary = np.vstack([X_bc, X_ic])
U_boundary = np.vstack([U_bc, U_ic])

X_boundary_t = torch.tensor(X_boundary, dtype=torch.float32, device=device)
U_boundary_t = torch.tensor(U_boundary, dtype=torch.float32, device=device)


# ---------------------------------------------------------------------
# 5. RAD resampling ("find the worst spots and focus there")
# ---------------------------------------------------------------------
def rad_resample(model, num_dense, num_points, k=1.0, c=1.0):
    """
    1. Draw a dense set of random candidate points in (0,1) x (0,1)
    2. Compute the PDE residual at each
    3. Turn residual magnitudes into a probability distribution
    4. Sample `num_points` new training points from that distribution
    """
    X_candidates = np.random.rand(num_dense, 1)
    T_candidates = np.random.rand(num_dense, 1)

    x_t = torch.tensor(X_candidates, dtype=torch.float32, device=device)
    t_t = torch.tensor(T_candidates, dtype=torch.float32, device=device)

    residual = pde_residual(model, x_t, t_t)
    eps = residual.detach().cpu().numpy().flatten()
    eps = np.abs(eps)

    eps_k = eps ** k
    p = eps_k / (np.mean(eps_k) + 1e-12) + c
    p = p / np.sum(p)

    idx = np.random.choice(num_dense, size=num_points, replace=False, p=p)
    return X_candidates[idx], T_candidates[idx]


# ---------------------------------------------------------------------
# 6. Training setup
# ---------------------------------------------------------------------
model = PINN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
mse = nn.MSELoss()

NUM_DOMAIN = 30           # initial / per-round residual points
NUM_DENSE = 5000          # candidate pool for RAD
K, C = 1.0, 1.0           # RAD hyperparameters
ITERS_PER_PRETRAIN = 5000
ITERS_PER_RESAMPLE = 500
NUM_RESAMPLE_ROUNDS = 20

loss_history = []


def train_step(X_dom, T_dom):
    optimizer.zero_grad()

    # PDE residual loss (interior points)
    residual = pde_residual(model, X_dom, T_dom)
    loss_pde = torch.mean(residual ** 2)

    # Boundary + initial condition loss
    u_pred_bc = model(X_boundary_t[:, 0:1], X_boundary_t[:, 1:2])
    loss_bc = mse(u_pred_bc, U_boundary_t)

    loss = loss_pde + loss_bc
    loss.backward()
    optimizer.step()
    return loss.item(), loss_pde.item(), loss_bc.item()


# ---------------------------------------------------------------------
# 7. Pretraining with initial random points
# ---------------------------------------------------------------------
X_dom_np = np.random.rand(NUM_DOMAIN, 1)
T_dom_np = np.random.rand(NUM_DOMAIN, 1)
X_dom = torch.tensor(X_dom_np, dtype=torch.float32, device=device)
T_dom = torch.tensor(T_dom_np, dtype=torch.float32, device=device)

print("=== Pretraining ===")
for it in range(ITERS_PER_PRETRAIN):
    loss, loss_pde, loss_bc = train_step(X_dom, T_dom)
    loss_history.append(loss)
    if it % 1000 == 0:
        print(f"iter {it:5d}  loss={loss:.4e}  pde={loss_pde:.4e}  bc={loss_bc:.4e}")


# ---------------------------------------------------------------------
# 8. RAD resampling rounds
# ---------------------------------------------------------------------
for round_idx in range(NUM_RESAMPLE_ROUNDS):
    X_dom_np, T_dom_np = rad_resample(model, NUM_DENSE, NUM_DOMAIN, k=K, c=C)
    X_dom = torch.tensor(X_dom_np, dtype=torch.float32, device=device)
    T_dom = torch.tensor(T_dom_np, dtype=torch.float32, device=device)

    for it in range(ITERS_PER_RESAMPLE):
        loss, loss_pde, loss_bc = train_step(X_dom, T_dom)
        loss_history.append(loss)

    print(f"Round {round_idx+1:2d}/{NUM_RESAMPLE_ROUNDS}  loss={loss:.4e}")


# ---------------------------------------------------------------------
# 9. Evaluate against the exact solution
# ---------------------------------------------------------------------
X_test = np.random.rand(1000, 1)
T_test = np.random.rand(1000, 1)
X_test_t = torch.tensor(X_test, dtype=torch.float32, device=device)
T_test_t = torch.tensor(T_test, dtype=torch.float32, device=device)

with torch.no_grad():
    u_pred = model(X_test_t, T_test_t).cpu().numpy()
u_true = exact_solution(X_test, T_test)

l2_error = np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true)
print(f"\nFinal L2 relative error: {l2_error:.4e}")


# ---------------------------------------------------------------------
# 10. Plots (saved to files, not popped up)
# ---------------------------------------------------------------------
# Loss curve
plt.figure(figsize=(7, 5))
plt.semilogy(loss_history)
plt.xlabel("Training iteration")
plt.ylabel("Total loss (log scale)")
plt.title("Training loss over time")
plt.tight_layout()
plt.savefig("loss_curve.png", dpi=150)
plt.close()

# Predicted vs exact solution heatmaps
x_grid = np.linspace(0, 1, 100)
t_grid = np.linspace(0, 1, 100)
X_grid, T_grid = np.meshgrid(x_grid, t_grid)

X_flat = X_grid.reshape(-1, 1)
T_flat = T_grid.reshape(-1, 1)
with torch.no_grad():
    U_pred_flat = model(
        torch.tensor(X_flat, dtype=torch.float32, device=device),
        torch.tensor(T_flat, dtype=torch.float32, device=device),
    ).cpu().numpy()
U_pred_grid = U_pred_flat.reshape(X_grid.shape)
U_true_grid = exact_solution(X_grid, T_grid)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
im0 = axes[0].pcolormesh(X_grid, T_grid, U_pred_grid, shading="auto")
axes[0].set_title("PINN prediction")
axes[0].set_xlabel("x"); axes[0].set_ylabel("t")
plt.colorbar(im0, ax=axes[0])

im1 = axes[1].pcolormesh(X_grid, T_grid, U_true_grid, shading="auto")
axes[1].set_title("Exact solution")
axes[1].set_xlabel("x"); axes[1].set_ylabel("t")
plt.colorbar(im1, ax=axes[1])

im2 = axes[2].pcolormesh(X_grid, T_grid, np.abs(U_pred_grid - U_true_grid), shading="auto")
axes[2].set_title("Absolute error")
axes[2].set_xlabel("x"); axes[2].set_ylabel("t")
plt.colorbar(im2, ax=axes[2])

plt.tight_layout()
plt.savefig("solution_comparison.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------
# 11. "Predicted vs Exact at several times" snapshot plot
#     (slices the solution at fixed t values, like a series of photos)
# ---------------------------------------------------------------------
snapshot_times = [0.00, 0.25, 0.50, 0.75, 1.00]
x_line = np.linspace(0, 1, 200).reshape(-1, 1)

fig, axes = plt.subplots(1, len(snapshot_times), figsize=(4 * len(snapshot_times), 4),
                          sharey=True)
fig.suptitle("PINN — Predicted vs Exact at Several Times", fontsize=14, fontweight="bold")
fig.text(0.5, 0.93, r"$u_t = u_{xx} + (\pi^2-1)e^{-t}\sin(\pi x)$",
         ha="center", fontsize=10)

for ax, t_val in zip(axes, snapshot_times):
    t_line = np.full_like(x_line, t_val)

    with torch.no_grad():
        u_pinn = model(
            torch.tensor(x_line, dtype=torch.float32, device=device),
            torch.tensor(t_line, dtype=torch.float32, device=device),
        ).cpu().numpy()
    u_exact = exact_solution(x_line, t_line)

    ax.plot(x_line, u_exact, "k-", label="Exact")
    ax.plot(x_line, u_pinn, "--", label="PINN")
    ax.set_title(f"t = {t_val:.2f}")
    ax.set_xlabel("x")
    ax.legend()
    ax.grid(alpha=0.3)

axes[0].set_ylabel("u(x, t)")
plt.tight_layout(rect=[0, 0, 1, 0.90])
plt.savefig("snapshots_vs_exact.png", dpi=150)
plt.close()

print("\nSaved plots: loss_curve.png, solution_comparison.png, snapshots_vs_exact.png")