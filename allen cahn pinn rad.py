"""
Solve the 1D Allen-Cahn equation with a Physics-Informed Neural Network (PINN),
using RAD (Residual-based Adaptive Distribution) sampling.

This is the standard benchmark version used in PINN literature
(Raissi et al., and also used in the RAD paper arXiv:2207.10289):

PDE:
    u_t = 0.0001 * u_xx - 5*(u^3 - u),   x in (-1, 1), t in (0, 1)

Initial condition:
    u(x, 0) = x^2 * cos(pi * x)

Periodic boundary conditions:
    u(-1, t) = u(1, t)
    u_x(-1, t) = u_x(1, t)

NOTE: Unlike the heat equation, there is NO simple closed-form exact solution
for Allen-Cahn. The solution develops a sharp, moving "interface" (a steep
transition region) -- this is exactly the kind of feature where RAD's
adaptive sampling helps the most compared to plain random sampling.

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
# 1. The neural network (same idea as before: (x,t) in -> u out)
# ---------------------------------------------------------------------
class PINN(nn.Module):
    def __init__(self, num_hidden_layers=4, num_neurons=64):
        super().__init__()
        layers = [nn.Linear(2, num_neurons), nn.Tanh()]
        for _ in range(num_hidden_layers - 1):
            layers += [nn.Linear(num_neurons, num_neurons), nn.Tanh()]
        layers += [nn.Linear(num_neurons, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        inputs = torch.cat([x, t], dim=1)
        return self.net(inputs)


# ---------------------------------------------------------------------
# 2. PDE residual: u_t - 0.0001*u_xx + 5*u^3 - 5*u
# ---------------------------------------------------------------------
def pde_residual(model, x, t):
    x = x.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)

    u = model(x, t)

    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u),
                               create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u),
                               create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x),
                                create_graph=True)[0]

    residual = u_t - 0.0001 * u_xx + 5.0 * (u ** 3) - 5.0 * u
    return residual


# ---------------------------------------------------------------------
# 3. Helper: get u AND u_x at given points (needed for periodic BC)
# ---------------------------------------------------------------------
def u_and_ux(model, x, t):
    x = x.clone().requires_grad_(True)
    u = model(x, t)
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u),
                               create_graph=True)[0]
    return u, u_x


# ---------------------------------------------------------------------
# 4. Fixed initial-condition points (t=0)
#    u(x,0) = x^2 * cos(pi*x),  x in [-1,1]
# ---------------------------------------------------------------------
N_IC = 100
x_ic_np = -1 + 2 * np.random.rand(N_IC, 1)          # x in [-1,1]
t_ic_np = np.zeros_like(x_ic_np)                     # t = 0
u_ic_np = (x_ic_np ** 2) * np.cos(np.pi * x_ic_np)   # known initial shape

X_ic = torch.tensor(x_ic_np, dtype=torch.float32, device=device)
T_ic = torch.tensor(t_ic_np, dtype=torch.float32, device=device)
U_ic = torch.tensor(u_ic_np, dtype=torch.float32, device=device)


# ---------------------------------------------------------------------
# 5. Fixed periodic-boundary points
#    For random t in [0,1]:
#       u(-1,t)   == u(1,t)
#       u_x(-1,t) == u_x(1,t)
# ---------------------------------------------------------------------
N_BC = 100
t_bc_np = np.random.rand(N_BC, 1)
x_left_np = -np.ones_like(t_bc_np)   # x = -1
x_right_np = np.ones_like(t_bc_np)   # x = +1

T_bc = torch.tensor(t_bc_np, dtype=torch.float32, device=device)
X_left = torch.tensor(x_left_np, dtype=torch.float32, device=device)
X_right = torch.tensor(x_right_np, dtype=torch.float32, device=device)


# ---------------------------------------------------------------------
# 6. RAD resampling -- same idea as the heat-equation version,
#    but candidates are drawn from x in [-1,1], t in [0,1]
# ---------------------------------------------------------------------
def rad_resample(model, num_dense, num_points, k=1.0, c=1.0):
    X_candidates = -1 + 2 * np.random.rand(num_dense, 1)  # x in [-1,1]
    T_candidates = np.random.rand(num_dense, 1)           # t in [0,1]

    x_t = torch.tensor(X_candidates, dtype=torch.float32, device=device)
    t_t = torch.tensor(T_candidates, dtype=torch.float32, device=device)

    residual = pde_residual(model, x_t, t_t)
    eps = np.abs(residual.detach().cpu().numpy().flatten())

    eps_k = eps ** k
    p = eps_k / (np.mean(eps_k) + 1e-12) + c
    p = p / np.sum(p)

    idx = np.random.choice(num_dense, size=num_points, replace=False, p=p)
    return X_candidates[idx], T_candidates[idx]


# ---------------------------------------------------------------------
# 7. Training setup
# ---------------------------------------------------------------------
model = PINN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
mse = nn.MSELoss()

NUM_DOMAIN = 100          # residual points per round (Allen-Cahn is harder -> more points)
NUM_DENSE = 10000         # candidate pool for RAD
K, C = 1.0, 1.0
ITERS_PER_PRETRAIN = 10000
ITERS_PER_RESAMPLE = 1000
NUM_RESAMPLE_ROUNDS = 30

loss_history = []


def train_step(X_dom, T_dom):
    optimizer.zero_grad()

    # 1) PDE residual loss (interior points)
    residual = pde_residual(model, X_dom, T_dom)
    loss_pde = torch.mean(residual ** 2)

    # 2) Initial condition loss
    u_pred_ic = model(X_ic, T_ic)
    loss_ic = mse(u_pred_ic, U_ic)

    # 3) Periodic boundary condition loss
    u_left, ux_left = u_and_ux(model, X_left, T_bc)
    u_right, ux_right = u_and_ux(model, X_right, T_bc)
    loss_bc = mse(u_left, u_right) + mse(ux_left, ux_right)

    loss = loss_pde + loss_ic + loss_bc
    loss.backward()
    optimizer.step()
    return loss.item(), loss_pde.item(), loss_ic.item(), loss_bc.item()


# ---------------------------------------------------------------------
# 8. Pretraining with initial random points
# ---------------------------------------------------------------------
X_dom_np = -1 + 2 * np.random.rand(NUM_DOMAIN, 1)
T_dom_np = np.random.rand(NUM_DOMAIN, 1)
X_dom = torch.tensor(X_dom_np, dtype=torch.float32, device=device)
T_dom = torch.tensor(T_dom_np, dtype=torch.float32, device=device)

print("=== Pretraining ===")
for it in range(ITERS_PER_PRETRAIN):
    loss, loss_pde, loss_ic, loss_bc = train_step(X_dom, T_dom)
    loss_history.append(loss)
    if it % 1000 == 0:
        print(f"iter {it:5d}  loss={loss:.4e}  pde={loss_pde:.4e}  "
              f"ic={loss_ic:.4e}  bc={loss_bc:.4e}")


# ---------------------------------------------------------------------
# 9. RAD resampling rounds
# ---------------------------------------------------------------------
for round_idx in range(NUM_RESAMPLE_ROUNDS):
    X_dom_np, T_dom_np = rad_resample(model, NUM_DENSE, NUM_DOMAIN, k=K, c=C)
    X_dom = torch.tensor(X_dom_np, dtype=torch.float32, device=device)
    T_dom = torch.tensor(T_dom_np, dtype=torch.float32, device=device)

    for it in range(ITERS_PER_RESAMPLE):
        loss, loss_pde, loss_ic, loss_bc = train_step(X_dom, T_dom)
        loss_history.append(loss)

    print(f"Round {round_idx+1:2d}/{NUM_RESAMPLE_ROUNDS}  loss={loss:.4e}  "
          f"pde={loss_pde:.4e}  ic={loss_ic:.4e}  bc={loss_bc:.4e}")


# ---------------------------------------------------------------------
# 10. Plots (saved to files)
# ---------------------------------------------------------------------
# Loss curve
plt.figure(figsize=(7, 5))
plt.semilogy(loss_history)
plt.xlabel("Training iteration")
plt.ylabel("Total loss (log scale)")
plt.title("Allen-Cahn PINN training loss")
plt.tight_layout()
plt.savefig("ac_loss_curve.png", dpi=150)
plt.close()

# Predicted solution heatmap u(x,t)
x_grid = np.linspace(-1, 1, 200)
t_grid = np.linspace(0, 1, 200)
X_grid, T_grid = np.meshgrid(x_grid, t_grid)

X_flat = X_grid.reshape(-1, 1)
T_flat = T_grid.reshape(-1, 1)
with torch.no_grad():
    U_pred_flat = model(
        torch.tensor(X_flat, dtype=torch.float32, device=device),
        torch.tensor(T_flat, dtype=torch.float32, device=device),
    ).cpu().numpy()
U_pred_grid = U_pred_flat.reshape(X_grid.shape)

plt.figure(figsize=(7, 5))
plt.pcolormesh(X_grid, T_grid, U_pred_grid, shading="auto", cmap="RdBu")
plt.colorbar(label="u(x,t)")
plt.xlabel("x")
plt.ylabel("t")
plt.title("PINN prediction: Allen-Cahn u(x,t)")
plt.tight_layout()
plt.savefig("ac_solution.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------
# 11. "Predicted at several times" snapshot plot
#     (no exact solution exists for Allen-Cahn, so this shows PINN only
#     -- watch the sharp interface form and move as t increases)
# ---------------------------------------------------------------------
snapshot_times = [0.00, 0.25, 0.50, 0.75, 1.00]
x_line = np.linspace(-1, 1, 300).reshape(-1, 1)

fig, axes = plt.subplots(1, len(snapshot_times), figsize=(4 * len(snapshot_times), 4),
                          sharey=True)
fig.suptitle("PINN — Allen-Cahn Predicted Solution at Several Times",
              fontsize=14, fontweight="bold", y=1.02)
fig.text(0.5, 0.94, r"$u_t = 0.0001\,u_{xx} - 5(u^3 - u)$",
         ha="center", fontsize=10)

for ax, t_val in zip(axes, snapshot_times):
    t_line = np.full_like(x_line, t_val)

    with torch.no_grad():
        u_pinn = model(
            torch.tensor(x_line, dtype=torch.float32, device=device),
            torch.tensor(t_line, dtype=torch.float32, device=device),
        ).cpu().numpy()

    ax.plot(x_line, u_pinn, "-", color="crimson", label="PINN")
    ax.axhline(1, color="gray", linestyle=":", linewidth=1)
    ax.axhline(-1, color="gray", linestyle=":", linewidth=1)
    ax.set_title(f"t = {t_val:.2f}")
    ax.set_xlabel("x")
    ax.set_ylim(-1.3, 1.3)
    ax.legend()
    ax.grid(alpha=0.3)

axes[0].set_ylabel("u(x, t)")
plt.tight_layout(rect=[0, 0, 1, 0.88])
plt.savefig("ac_snapshots.png", dpi=150)
plt.close()

print("\nSaved plots: ac_loss_curve.png, ac_solution.png, ac_snapshots.png")
print("(No exact-solution comparison: Allen-Cahn has no simple closed-form solution.)")