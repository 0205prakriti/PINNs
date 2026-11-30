"""Shared code for the DWE and phase-lagging (PLE) PINN experiments: problem setup, exact solutions,
hard-constrained ansatz, RAD sampling, Adam -> L-BFGS training, evaluation, plots and the KAN layer.
Select the problem with DWE_PROBLEM=dwe | ple_src | ple_nosrc."""
import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
SMOKE = os.environ.get("DWE_SMOKE") == "1"
SEEDS = [int(s) for s in os.environ.get("DWE_SEEDS", "0" if SMOKE else "0,1,2").split(",")]
FORCE_IC2 = os.environ.get("DWE_IC2")          # None | "hard" | "drop"
PROBLEM = os.environ.get("DWE_PROBLEM", "dwe")
if PROBLEM not in ("dwe", "ple_src", "ple_nosrc"):
    raise ValueError("DWE_PROBLEM must be dwe, ple_src or ple_nosrc")
IS_PLE = PROBLEM != "dwe"
Q_SRC = 0.0 if PROBLEM == "ple_nosrc" else 1.0  # source amplitude
FILE_PREFIX = "dwe_" if not IS_PLE else PROBLEM + "_"
PROBLEM_NAME = {"dwe": "DWE (Eq. 7)", "ple_src": "PLE with source (Eq. 6)",
                "ple_nosrc": "PLE without source"}[PROBLEM]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PI = np.pi
SC = 1.0 / (4 * PI ** 2)            # critical lag, sc ~ 0.0253
DT = 0.0004                          # paper's time step
T_SNAPS = [2 * DT, 20 * DT, 200 * DT, 2000 * DT]
T_MAX = T_SNAPS[-1]                  # 0.8: training/evaluation horizon

# (tau0, label, figure, IC2 treatment)
TAU_CONFIGS = [
    (0.001 * SC, "tau0=0.001xsc (very small lag)",   "Figure_3", "drop"),
    (0.25 * SC,  "tau0=0.25xsc  (quarter critical)", "Figure_4", "hard"),
    (0.5 * SC,   "tau0=0.5xsc   (half critical)",    "Figure_5", "hard"),
]
if IS_PLE:   # PLE has a single initial condition: always the t^1 ansatz
    TAU_CONFIGS = [(tau, lab, fig, "none") for tau, lab, fig, _ in TAU_CONFIGS]

if SMOKE:
    B = dict(n_dom=200, n_dense=800, iters_pre=30, iters_rad=5, rounds=2,
             n_lbfgs=400, lb_rounds=1, lb_iters=5, n_test=500)
else:
    B = dict(n_dom=2000, n_dense=20000, iters_pre=10000, iters_rad=800, rounds=25,
             n_lbfgs=4000, lb_rounds=10, lb_iters=300, n_test=5000)
LR0, LR_END = 1e-3, 1e-5
W = dict(pde=1.0)                    # single loss-weight dict, used in every phase


def _init_save_dir():
    """Use Google Drive only if it is already mounted (mount it in the notebook first).
    drive.mount() cannot ask for authorisation from inside a subprocess."""
    d = os.environ.get("DWE_SAVE_DIR")
    if d is None and os.path.isdir("/content/drive/MyDrive"):
        d = "/content/drive/MyDrive/DWE_PINN"
    if d is None:
        d = "."
        if os.path.isdir("/content"):
            print("WARNING: Google Drive is not mounted; results go to /content and are lost "
                  "when the runtime disconnects.")
    os.makedirs(d, exist_ok=True)
    return d


SAVE_DIR = _init_save_dir()


def save_path(fn):
    return os.path.join(SAVE_DIR, fn)


def tt(a):
    return torch.tensor(a, dtype=torch.float64, device=device)


# ---------------------------------------------------------------------------
# exact solution and its verification
# ---------------------------------------------------------------------------
def exact_solution(x, t, tau0):
    return _exact_ple(x, t, tau0) if IS_PLE else _exact_dwe(x, t, tau0)


_PLE_CACHE = {}


def ple_modal(tau0, q, t_end=T_MAX):
    """Method of steps for T'(t) = -pi^2 T(t-tau0) + q e^{-(t-tau0)}, T = 1 on [-tau0, 0].
    Step h = tau0/m <= 1e-5. The right side does not depend on T(t), so each RK4 step is Simpson's
    rule; values are stored on the half-step grid because they are needed later as delayed values."""
    p2 = np.pi ** 2
    m = max(40, int(np.ceil(tau0 / 1e-5)))
    h = tau0 / m
    n = int(np.ceil(t_end / h)) + 1
    T = np.empty(2 * n + 1); T[0] = 1.0
    lag = 2 * m
    k_idx = np.arange(2 * n + 1)
    for i in range(n):
        k = 2 * i; t = k * h / 2
        d0 = 1.0 if k - lag <= 0 else T[k - lag]
        d1 = 1.0 if k + 1 - lag <= 0 else T[k + 1 - lag]
        d2 = 1.0 if k + 2 - lag <= 0 else T[k + 2 - lag]
        f0 = -p2 * d0 + q * np.exp(-(t - tau0))
        f1 = -p2 * d1 + q * np.exp(-(t + h / 2 - tau0))
        f2 = -p2 * d2 + q * np.exp(-(t + h - tau0))
        T[k + 2] = T[k] + h / 6 * (f0 + 4 * f1 + f2)
        T[k + 1] = T[k] + h / 24 * (5 * f0 + 8 * f1 - f2)
    return k_idx * h / 2, T


def _exact_ple(x, t, tau0):
    key = (tau0, Q_SRC)
    if key not in _PLE_CACHE:
        _PLE_CACHE[key] = ple_modal(tau0, Q_SRC)
    tg, Tg = _PLE_CACHE[key]
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    return np.sin(np.pi * x) * np.interp(t, tg, Tg)


def _exact_dwe(x, t, tau0):
    """u = sin(pi x) g(t), tau0 g'' + g' + pi^2 g = exp(-t), g(0)=1, g'(0)=0. Needs 0<tau0<sc."""
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    p2 = np.pi ** 2
    if not (0.0 < tau0 < 1.0 / (4.0 * p2)):
        raise ValueError("This formula requires 0 < tau0 < SC.")
    s = np.sqrt(1.0 - 4.0 * p2 * tau0)
    r_slow = -2.0 * p2 / (1.0 + s)          # cancellation-free form of the slow root
    r_fast = -(1.0 + s) / (2.0 * tau0)
    A = 1.0 / (tau0 + p2 - 1.0)             # particular solution A exp(-t)
    C_fast = (r_slow * (1.0 - A) - A) / (r_slow - r_fast)
    C_slow = 1.0 - A - C_fast
    g = A * np.exp(-t) + C_slow * np.exp(r_slow * t) + C_fast * np.exp(r_fast * t)
    return np.sin(np.pi * x) * g


def layer_width(tau0):
    """Time scale of the fast (initial-layer) mode, 1/|r_fast| = 2 tau0 / (1 + sqrt(1 - 4 pi^2 tau0))."""
    return 2.0 * tau0 / (1.0 + np.sqrt(1.0 - 4.0 * np.pi ** 2 * tau0))


def verify_exact_solution(tau0, tol=1e-9):
    if IS_PLE:
        return _verify_ple(tau0)
    return _verify_dwe(tau0, tol)


def _verify_ple(tau0, tol=1e-8):
    """Method of steps vs numerical inverse Laplace transform (de Hoog, 30 digits)."""
    import mpmath as mp
    mp.mp.dps = 30
    p2, tau, q = mp.pi ** 2, mp.mpf(tau0), Q_SRC
    F = lambda s: (1 - p2 * (1 - mp.exp(-s * tau)) / s + q * mp.exp(tau) / (s + 1)) / (s + p2 * mp.exp(-s * tau))
    lap = np.array([float(mp.invertlaplace(F, tv, method="dehoog")) for tv in T_SNAPS])
    g = exact_solution(np.full(len(T_SNAPS), 0.5), np.array(T_SNAPS), tau0)
    err = float(np.max(np.abs(g - lap)))
    print(f"  exact-solution check tau0={tau0/SC:.3f}xsc ({PROBLEM}): "
          f"max|method of steps - inverse Laplace| = {err:.2e}   T(t_snaps) = {np.round(g, 5)}")
    if err > tol:
        raise AssertionError("PLE exact solution disagrees with the Laplace inversion")
    return err


def _verify_dwe(tau0, tol=1e-9):
    """Compare the closed form with a Radau integration of the modal ODE (rtol 1e-12)."""
    from scipy.integrate import solve_ivp
    f = lambda t, y: [y[1], (np.exp(-t) - y[1] - PI ** 2 * y[0]) / tau0]
    ts = np.array(T_SNAPS)
    sol = solve_ivp(f, [0.0, ts[-1]], [1.0, 0.0], method="Radau",
                    rtol=1e-12, atol=1e-14, t_eval=ts)
    g = _exact_dwe(np.full_like(ts, 0.5), ts, tau0)          # sin(pi/2) = 1
    err = float(np.max(np.abs(g - sol.y[0])))
    print(f"  exact-solution check tau0={tau0/SC:.3f}xsc: max|closed form - Radau| = {err:.2e}"
          f"   (initial-layer width {layer_width(tau0):.2e})")
    if err > tol:
        raise AssertionError("exact_solution disagrees with the modal ODE")
    return err


# ---------------------------------------------------------------------------
# model: network + exact IC/BC ansatz
# ---------------------------------------------------------------------------
class Constrained(nn.Module):
    """u = sin(pi x) + phi(t) * x(1-x) * net(x, t/T_MAX).   Network sees t/T_MAX in [0,1].
    power=1 (IC2 dropped): phi = t.
    power=2 (IC2 hard):    phi = (1 - exp(-t/ell))^2, ell = initial-layer width.
        phi(0) = phi'(0) = 0, so u(x,0)=sin(pi x) and u_t(x,0)=0 still hold exactly, but
        phi saturates at 1 once t >> ell, so net stays O(1). With plain t^2 the net would have
        to output about -2800 near t=0 (tau0=0.25 sc) and -6 at t=0.8."""
    def __init__(self, net, power, ell=None):
        super().__init__()
        self.net, self.power, self.ell = net, power, ell

    def forward(self, x, t):
        if self.power == 2:
            phi = (1.0 - torch.exp(-t / self.ell)) ** 2
        else:
            phi = t
        return torch.sin(PI * x) + phi * x * (1.0 - x) * self.net(x, t / T_MAX)


def pde_residual(model, x, t, tau0):
    return _residual_ple(model, x, t, tau0) if IS_PLE else _residual_dwe(model, x, t, tau0)


def _residual_ple(model, x, t, tau0):
    """u_t(x,s) - u_xx(x, max(s - tau0, 0)) - q exp(-(s - tau0)) sin(pi x)."""
    x = x.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)
    u = model(x, t)
    u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
    td = torch.clamp(t.detach() - tau0, min=0.0)
    ud = model(x, td)
    ud_x = torch.autograd.grad(ud, x, torch.ones_like(ud), create_graph=True)[0]
    ud_xx = torch.autograd.grad(ud_x, x, torch.ones_like(ud_x), create_graph=True)[0]
    f = Q_SRC * torch.exp(-(t - tau0)) * torch.sin(PI * x)
    return u_t - ud_xx - f


def _residual_dwe(model, x, t, tau0):
    x = x.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)
    u = model(x, t)
    u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
    u_tt = torch.autograd.grad(u_t, t, torch.ones_like(u_t), create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
    f = torch.exp(-t) * torch.sin(PI * x)
    return u_t + tau0 * u_tt - u_xx - f


# ---------------------------------------------------------------------------
# collocation sampling (uniform + clustered near t=0) and RAD
# ---------------------------------------------------------------------------
def _sample_np(n):
    n_b = n // 2
    x = np.random.rand(n, 1)
    t = np.concatenate([T_MAX * np.random.rand(n - n_b, 1),
                        T_MAX * np.random.beta(0.3, 1.0, size=(n_b, 1))], axis=0)
    return x, t


def sample_domain(n):
    x, t = _sample_np(n)
    return tt(x), tt(t)


def rad_resample(model, n_dense, n_pts, tau0, k=1.0, c=1.0, chunk=5000):
    """Residual-based adaptive distribution (Wu et al. 2023), k=1, c=1."""
    Xc, Tc = _sample_np(n_dense)
    eps = np.concatenate([
        np.abs(pde_residual(model, tt(Xc[i:i + chunk]), tt(Tc[i:i + chunk]), tau0)
               .detach().cpu().numpy().ravel())
        for i in range(0, n_dense, chunk)])
    ek = eps ** k
    p = ek / (np.mean(ek) + 1e-12) + c
    p = p / p.sum()
    idx = np.random.choice(n_dense, size=n_pts, replace=False, p=p)
    return tt(Xc[idx]), tt(Tc[idx])


# ---------------------------------------------------------------------------
# evaluation (fixed test set, t in [0, T_MAX])
# ---------------------------------------------------------------------------
_TEST = {}


def _test_set():
    if "x" not in _TEST:
        rng = np.random.RandomState(12345)
        _TEST["x"] = rng.rand(B["n_test"], 1)
        _TEST["t"] = T_MAX * rng.rand(B["n_test"], 1)
    return _TEST["x"], _TEST["t"]


def _predict(model, x, t):
    with torch.no_grad():
        return model(tt(x), tt(t)).cpu().numpy()


def evaluate(model, tau0):
    x, t = _test_set()
    u_pred, u_true = _predict(model, x, t), exact_solution(x, t, tau0)
    out = {"l2": float(np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true)),
           "rmse": float(np.sqrt(np.mean((u_pred - u_true) ** 2)))}
    x_line = np.linspace(0, 1, 300).reshape(-1, 1)
    rel, mx, mean, scale = [], [], [], []
    for tv in T_SNAPS:
        t_line = np.full_like(x_line, tv)
        ue, up = exact_solution(x_line, t_line, tau0), _predict(model, x_line, t_line)
        rel.append(float(np.linalg.norm(up - ue) / np.linalg.norm(ue)))
        mx.append(float(np.max(np.abs(up - ue))))
        mean.append(float(np.mean(np.abs(up - ue))))
        scale.append(float(np.max(np.abs(ue))))
    out.update(rel_l2=rel, max_abs=mx, mean_abs=mean, true_scale=scale)
    # u_t(x,0): exactly 0 for the hard (power 2) ansatz, free for t^1
    xs = tt(np.linspace(0, 1, 101).reshape(-1, 1))
    t0 = tt(np.zeros((101, 1))).requires_grad_(True)
    ut0 = torch.autograd.grad(model(xs, t0).sum(), t0)[0]
    out["ut0_max"] = float(ut0.abs().max())
    return out


# ---------------------------------------------------------------------------
# training: Adam (cosine LR) -> RAD rounds (Adam) -> L-BFGS on a fixed RAD batch
# ---------------------------------------------------------------------------
def train(make_net, tau0, ic2_mode, seed, label, name):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = make_net().to(device).double()
    model = Constrained(net, 2 if ic2_mode == "hard" else 1, ell=layer_width(tau0)).to(device).double()
    n_params = sum(p.numel() for p in net.parameters())
    print(f"\n{'=' * 64}\n[{name}] {label} | seed {seed} | IC2: {ic2_mode} "
          f"({'saturating (1-e^(-t/ell))^2' if model.power == 2 else 't^1'} ansatz) | params {n_params:,}\n{'=' * 64}")
    print(f"  problem: {PROBLEM_NAME}")
    print(f"  BC and IC(s) hold exactly by construction -> loss = PDE residual only; "
          f"collocation {B['n_dom']}, T in [0, {T_MAX}]")

    def total_loss(X, T):
        parts = {"pde": torch.mean(pde_residual(model, X, T, tau0) ** 2)}
        return sum(W[k] * v for k, v in parts.items()), {k: v.item() for k, v in parts.items()}

    n_adam = B["iters_pre"] + B["rounds"] * B["iters_rad"]
    opt = torch.optim.Adam(model.parameters(), lr=LR0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_adam, eta_min=LR_END)
    history, marks = [], {}
    t_start = time.time()

    def adam_step(X, T):
        opt.zero_grad()
        loss, parts = total_loss(X, T)
        loss.backward()
        opt.step()
        sched.step()
        return loss.item(), parts

    print("  Phase 1: Adam pretraining")
    X, T = sample_domain(B["n_dom"])
    marks["adam"] = len(history)
    for it in range(B["iters_pre"]):
        loss, parts = adam_step(X, T)
        history.append(loss)
        if it % max(1, B["iters_pre"] // 5) == 0:
            print(f"    iter {it:6d}  lr={sched.get_last_lr()[0]:.1e}  pde={parts['pde']:.3e}")

    print("  Phase 2: RAD rounds (Adam)")
    marks["rad"] = len(history)
    for r in range(B["rounds"]):
        X, T = rad_resample(model, B["n_dense"], B["n_dom"], tau0)
        for _ in range(B["iters_rad"]):
            loss, parts = adam_step(X, T)
            history.append(loss)
        if (r + 1) % 5 == 0 or SMOKE:
            print(f"    RAD round {r + 1:2d}/{B['rounds']}  lr={sched.get_last_lr()[0]:.1e}  "
                  f"pde={parts['pde']:.3e}")

    print("  Phase 3: L-BFGS (fixed RAD batch, persistent optimizer)")
    marks["lbfgs"] = len(history)
    Xd, Td = rad_resample(model, B["n_dense"], B["n_lbfgs"], tau0)
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=B["lb_iters"],
                              history_size=100, tolerance_grad=1e-9,
                              tolerance_change=1e-12, line_search_fn="strong_wolfe")
    for rd in range(B["lb_rounds"]):
        step_losses = []

        def closure():
            lbfgs.zero_grad()
            loss, _ = total_loss(Xd, Td)
            loss.backward()
            step_losses.append(loss.item())
            return loss

        lbfgs.step(closure)
        history.extend(step_losses)
        print(f"    L-BFGS round {rd + 1:2d}/{B['lb_rounds']}  pde={step_losses[-1]:.4e}  "
              f"({len(step_losses)} evals)")

    res = evaluate(model, tau0)
    res.update(params=n_params, ic2_mode=ic2_mode, seed=seed, seconds=time.time() - t_start,
               final_loss=history[-1])
    if hasattr(net, "diagnostics"):
        xs, ts = _test_set()
        res["diag"] = net.diagnostics(tt(xs), tt(ts / T_MAX))
        print(f"  diagnostics: {res['diag']}")
    print(f"  pooled rel-L2 (t in [0,{T_MAX}]) = {res['l2']:.4e}   RMSE = {res['rmse']:.3e}   "
          f"max|u_t(x,0)| = {res['ut0_max']:.2e}   [{res['seconds']:.0f}s]")
    for tv, rl, ma, sc_ in zip(T_SNAPS, res["rel_l2"], res["max_abs"], res["true_scale"]):
        print(f"    t={tv:.4f} ({int(round(tv / DT))}xDt): rel_L2={rl:.3e}  max_abs={ma:.3e}  "
              f"(true scale {sc_:.3e})")
    return model, history, marks, res


# ---------------------------------------------------------------------------
# plotting
# ---------------------------------------------------------------------------
def plot_snapshots(model, tau0, label, fig_name, title, color, l2, name):
    x_line = np.linspace(0, 1, 300).reshape(-1, 1)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle(f"{title} vs exact solution - {PROBLEM_NAME} - {label}\n"
                 f"tau0={tau0:.5f} ({tau0 / SC:.3f}xsc) | pooled L2={l2:.2e} | {fig_name}",
                 fontsize=11, fontweight="bold", y=1.02)
    for ax, tv in zip(axes, T_SNAPS):
        t_line = np.full_like(x_line, tv)
        ax.plot(x_line, exact_solution(x_line, t_line, tau0), "k-", lw=2.5, label="Exact")
        ax.plot(x_line, _predict(model, x_line, t_line), "--", color=color, lw=2.0, label=title)
        ax.set_title(f"t={tv:.4f}\n({int(round(tv / DT))}xDt)", fontsize=10)
        ax.set_xlabel("x"); ax.set_ylabel("u(x,t)")
        ax.legend(fontsize=7); ax.grid(alpha=0.3); ax.set_xlim(0, 1)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(save_path(f"{FILE_PREFIX}{name}_{fig_name}.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_loss(history, marks, label, fig_name, name):
    plt.figure(figsize=(8, 4))
    plt.semilogy(history)
    plt.axvline(marks["rad"], color="blue", ls="--", lw=1.2, label="RAD rounds start")
    plt.axvline(marks["lbfgs"], color="red", ls="--", lw=1.2, label="L-BFGS starts")
    plt.title(f"PDE loss - {PROBLEM_NAME} - {label}"); plt.xlabel("iteration / function evaluation")
    plt.ylabel("loss (log)"); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(save_path(f"{FILE_PREFIX}{name}_loss_{fig_name}.png"), dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# experiment driver
# ---------------------------------------------------------------------------
def run_experiment(name, title, make_net, color):
    print(f"Using device: {device} | seeds {SEEDS} | save dir {SAVE_DIR}")
    if SMOKE:
        print("*** SMOKE MODE: tiny budgets, numbers are meaningless ***")
    print("\nExact-solution verification (Radau on the modal ODE):")
    for tau0, _, _, _ in TAU_CONFIGS:
        verify_exact_solution(tau0)

    out = {"_meta": {"name": name, "title": title, "problem": PROBLEM, "seeds": SEEDS, "budget": B, "smoke": SMOKE,
                     "T_MAX": T_MAX}}
    for tau0, label, fig_name, ic2 in TAU_CONFIGS:
        ic2 = ic2 if IS_PLE else (FORCE_IC2 or ic2)
        runs, first = [], None
        for seed in SEEDS:
            model, hist, marks, res = train(make_net, tau0, ic2, seed, label, name)
            runs.append(res)
            if first is None:
                first = (model, hist, marks)
        plot_snapshots(first[0], tau0, label, fig_name, title, color, runs[0]["l2"], name)
        plot_loss(first[1], first[2], label, fig_name, name)
        l2 = np.array([r["l2"] for r in runs])
        ma = np.array([r["max_abs"] for r in runs])
        out[fig_name] = {
            "tau0": tau0, "label": label, "ic2_mode": ic2,
            "layer_width": tau0 if IS_PLE else layer_width(tau0),
            "params": runs[0]["params"], "seeds": SEEDS,
            "l2_runs": l2.tolist(), "l2_mean": float(l2.mean()), "l2_std": float(l2.std()),
            "max_abs_mean": ma.mean(0).tolist(), "max_abs_std": ma.std(0).tolist(),
            "rel_l2_mean": np.mean([r["rel_l2"] for r in runs], 0).tolist(),
            "runs": runs,
        }
    json.dump(out, open(save_path(f"{FILE_PREFIX}{name}_results.json"), "w"), indent=2)

    figs = [c[2] for c in TAU_CONFIGS]
    plt.figure(figsize=(8, 5))
    m = [out[f]["l2_mean"] for f in figs]; s = [out[f]["l2_std"] for f in figs]
    plt.bar([f"{c[0] / SC:g}xsc\n({c[2]})" for c in TAU_CONFIGS], m, yerr=s, capsize=5,
            color=color, alpha=0.85, edgecolor="black")
    plt.yscale("log"); plt.ylabel(f"pooled rel-L2 on t in [0,{T_MAX}] (mean +- std, {len(SEEDS)} seeds)")
    plt.title(f"{title} - {PROBLEM_NAME}"); plt.tight_layout()
    plt.savefig(save_path(f"{FILE_PREFIX}{name}_error_chart.png"), dpi=150); plt.close()

    print(f"\n{'=' * 72}\nSUMMARY - {title} - {PROBLEM_NAME}  ({len(SEEDS)} seeds)\n{'=' * 72}")
    print(f"  {'tau0':<34}{'IC2':<7}{'tau0' if IS_PLE else 'layer width':<13}pooled rel-L2 (mean +- std)")
    for f in figs:
        o = out[f]
        print(f"  {o['label']:<34}{o['ic2_mode']:<7}{o['layer_width']:<13.2e}"
              f"{o['l2_mean']:.3e} +- {o['l2_std']:.1e}")
    print(f"\nSaved: {FILE_PREFIX}{name}_results.json, {FILE_PREFIX}{name}_<fig>.png, "
          f"{FILE_PREFIX}{name}_loss_<fig>.png, {FILE_PREFIX}{name}_error_chart.png")
    compare_results()
    return out


NAMES = [("tanh", "Tanh"), ("siren", "SIREN"), ("repnn", "RepNN"),
         ("kan_only", "KAN-only"), ("hybrid", "Hybrid")]


def compare_results():
    """Print a table from whichever <prefix><name>_results.json files exist (current DWE_PROBLEM)."""
    found = {}
    for key, nm in NAMES:
        p = save_path(f"{FILE_PREFIX}{key}_results.json")
        if os.path.exists(p):
            found[nm] = json.load(open(p))
    if len(found) < 2:
        return
    print(f"\n{'=' * 72}\nCOMPARISON - {PROBLEM_NAME} (pooled rel-L2, mean +- std over seeds)\n{'=' * 72}")
    for _, label, fig, _ in TAU_CONFIGS:
        print(f"  {label}")
        for nm, d in found.items():
            o = d[fig]
            tag = " [SMOKE]" if d["_meta"].get("smoke") else ""
            print(f"    {nm:<10} {o['l2_mean']:.3e} +- {o['l2_std']:.1e}  "
                  f"(n={len(o['seeds'])}, params={o['params']:,}){tag}")
    print("  Differences smaller than the seed spread are not meaningful; networks are not "
          "parameter-matched.")


# ---------------------------------------------------------------------------
# KAN layer (shared by dwe_kan_only.py and dwe_hybrid.py)
# ---------------------------------------------------------------------------
class KANLayer(nn.Module):
    """
    y_j = sum_i [ Wb[j,i] * GELU(x_i)  +  sum_m Ws[j,i,m] * s[j,i] * B_m(x_i) ]
    B_m are cubic B-splines on a FIXED grid over grid_range. Outside the grid range the
    spline terms vanish and only the GELU base branch remains.
    """
    def __init__(self, in_f, out_f, grid_size=8, spline_order=3, grid_range=(-1.0, 1.0)):
        super().__init__()
        self.in_f, self.out_f = in_f, out_f
        self.G, self.k = grid_size, spline_order
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = torch.arange(-spline_order, grid_size + spline_order + 1) * h + grid_range[0]
        self.register_buffer("grid", grid.expand(in_f, -1).contiguous())
        self.base_weight = nn.Parameter(torch.empty(out_f, in_f))
        self.spline_weight = nn.Parameter(torch.empty(out_f, in_f, grid_size + spline_order))
        self.spline_scaler = nn.Parameter(torch.ones(out_f, in_f))
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.base_weight, a=np.sqrt(5))
            self.spline_weight.normal_(0.0, 0.1 / np.sqrt(in_f))

    def b_splines(self, x):
        """Cox-de Boor recursion. x: (batch, in_f) -> (batch, in_f, G+k)."""
        grid = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.k + 1):
            bases = ((x - grid[:, :-(k + 1)]) / (grid[:, k:-1] - grid[:, :-(k + 1)]) * bases[:, :, :-1]
                     + (grid[:, k + 1:] - x) / (grid[:, k + 1:] - grid[:, 1:(-k)]) * bases[:, :, 1:])
        return bases

    def forward(self, x):
        base = F.linear(F.gelu(x), self.base_weight)
        w = (self.spline_weight * self.spline_scaler.unsqueeze(-1)).reshape(self.out_f, -1)
        spl = F.linear(self.b_splines(x).reshape(x.shape[0], -1), w)
        return base + spl
