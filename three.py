"""

  ASSIGNMENT 001 — Problem 3


  Learn the oscillatory function

        f(x) = 5 + Σ_{k=1}^{4} sin(kx),   x ∈ [−π, 0)
               cos(10x),                    x ∈ [0,  π]

  Tasks:
    (3)   Shallow network (1 hidden layer), 200 uniform training points.
          Widths: {10, 30, 100, 300, 1000}
          10 seeds → mean & std of relative L2 error. Plot error vs width.

    (3a)  Same but with 2 hidden layers (deep network). Compare.

    (3b)  Same as (3) but with only 20 training points. Compare.



NOTE: This runs 10 seeds × 5 widths × 3 experiments = 150 training runs.
      Expect a few minutes of runtime.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")


# ── Reproducibility 
def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)


# ── Target function 
def target_function(x: torch.Tensor) -> torch.Tensor:
    """
    f(x) = 5 + Σ_{k=1}^4 sin(kx)   for x < 0
           cos(10x)                  for x ≥ 0
    """
    return torch.where(
        x < 0,
        5 + sum(torch.sin(k * x) for k in range(1, 5)),
        torch.cos(10 * x)
    )


# ── Network architectures 
class ShallowReLU(nn.Module):
    """1 hidden layer, ReLU: input → Linear → ReLU → Linear → output"""
    def __init__(self, width: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, width),
            nn.ReLU(),
            nn.Linear(width, 1)
        )

    def forward(self, x):
        return self.net(x)


class DeepReLU(nn.Module):
    """2 hidden layers, ReLU: input → Linear → ReLU → Linear → ReLU → Linear → output"""
    def __init__(self, width: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, 1)
        )

    def forward(self, x):
        return self.net(x)


def relative_l2_error(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    """|| y_pred - y_true ||_2  /  || y_true ||_2"""
    num   = torch.sqrt(torch.sum((y_pred - y_true) ** 2))
    denom = torch.sqrt(torch.sum(y_true ** 2))
    return (num / denom).item()


# ── Core experiment 
def run_experiment(ModelClass,
                   widths:  list,
                   n_train: int,
                   n_test:  int   = 1000,
                   n_seeds: int   = 10,
                   epochs:  int   = 10000,
                   lr:      float = 1e-3,
                   label:   str   = "") -> dict:
    """
    For each width and seed: build, train, evaluate.
    Returns  { width → (mean_error, std_error) }.
    """
    x_test = torch.linspace(-np.pi, np.pi, n_test).unsqueeze(1)
    y_test = target_function(x_test.squeeze()).unsqueeze(1)

    results = {}

    for width in widths:
        errors = []
        for seed in range(n_seeds):
            set_seed(seed)

            x_np = np.random.uniform(-np.pi, np.pi, n_train)
            x_tr = torch.tensor(x_np, dtype=torch.float32).unsqueeze(1)
            y_tr = target_function(x_tr.squeeze()).unsqueeze(1)

            model   = ModelClass(width)
            opt     = optim.Adam(model.parameters(), lr=lr)
            loss_fn = nn.MSELoss()

            for _ in range(epochs):
                model.train()
                opt.zero_grad()
                loss = loss_fn(model(x_tr), y_tr)
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                y_pred = model(x_test)
            errors.append(relative_l2_error(y_pred, y_test))

        mean_err = float(np.mean(errors))
        std_err  = float(np.std(errors))
        results[width] = (mean_err, std_err)
        print(f"    {label}  width={width:4d}  →  "
              f"mean err = {mean_err:.4f}  ±  {std_err:.4f}")

    return results


# ── Plot: error vs width 
def plot_error_vs_width(results_dict: dict, title: str, filename: str):
    """Log-log plot of mean ± std error for each configuration."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colours = ["steelblue", "crimson", "darkorange"]

    for (label, results), colour in zip(results_dict.items(), colours):
        widths = sorted(results.keys())
        means  = [results[w][0] for w in widths]
        stds   = [results[w][1] for w in widths]
        ax.errorbar(widths, means, yerr=stds,
                    marker="o", markersize=6, linewidth=2, capsize=5,
                    label=label, color=colour)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Network Width", fontsize=12)
    ax.set_ylabel("Relative L² Error", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=120, bbox_inches="tight")
    plt.show()
    print(f"  ✓ Plot saved → {filename}")


# ── Plot: true vs predicted 
def plot_predictions(ModelClass, width: int, n_train: int,
                     title: str, filename: str,
                     seed: int = 0, epochs: int = 10000, lr: float = 1e-3):
    """Train one model and overlay true f vs network prediction."""
    set_seed(seed)
    x_np = np.random.uniform(-np.pi, np.pi, n_train)
    x_tr = torch.tensor(x_np, dtype=torch.float32).unsqueeze(1)
    y_tr = target_function(x_tr.squeeze()).unsqueeze(1)

    model   = ModelClass(width)
    opt     = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(x_tr), y_tr)
        loss.backward()
        opt.step()

    x_test = torch.linspace(-np.pi, np.pi, 1000).unsqueeze(1)
    y_test = target_function(x_test.squeeze())
    model.eval()
    with torch.no_grad():
        y_pred = model(x_test).squeeze()

    err = relative_l2_error(y_pred.unsqueeze(1), y_test.unsqueeze(1))

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x_test.numpy(), y_test.numpy(), lw=2, color="steelblue",
            label="True f(x)")
    ax.plot(x_test.numpy(), y_pred.numpy(), lw=1.5, linestyle="--",
            color="crimson", label=f"Network (rel-L2={err:.4f})")
    ax.scatter(x_np, y_tr.numpy(), s=8, color="black", zorder=5,
               label="Train pts")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=120, bbox_inches="tight")
    plt.show()
    print(f"  ✓ Plot saved → {filename}")


# ── Main 
def main():
    print("=" * 60)
    print("  PROBLEM 3 — Learning f(x) with ReLU Networks")
    print("=" * 60)

    widths  = [10, 30, 100, 300, 1000]
    n_seeds = 10
    epochs  = 10000
    lr      = 1e-3

    # ── Part 3: Shallow, 200 training points 
    print("\n  [Part 3] Shallow (1 hidden layer), 200 training points")
    res_shallow_200 = run_experiment(
        ShallowReLU, widths, n_train=200, n_seeds=n_seeds,
        epochs=epochs, lr=lr, label="Shallow-200"
    )

    plot_predictions(ShallowReLU, width=10,   n_train=200,
                     title="Problem 3 — Shallow, width=10,  200 pts",
                     filename="p3_shallow_w10.png",   epochs=epochs, lr=lr)
    plot_predictions(ShallowReLU, width=1000, n_train=200,
                     title="Problem 3 — Shallow, width=1000, 200 pts",
                     filename="p3_shallow_w1000.png", epochs=epochs, lr=lr)

    # ── Part 3a: Deep, 200 training points
    print("\n  [Part 3a] Deep (2 hidden layers), 200 training points")
    res_deep_200 = run_experiment(
        DeepReLU, widths, n_train=200, n_seeds=n_seeds,
        epochs=epochs, lr=lr, label="Deep-200"
    )

    plot_error_vs_width(
        {"Shallow (1 layer), 200 pts": res_shallow_200,
         "Deep   (2 layers), 200 pts": res_deep_200},
        title    = "Problem 3 — Shallow vs Deep (200 training pts)",
        filename = "p3_shallow_vs_deep.png"
    )

    # ── Part 3b: Shallow, 20 training points 
    print("\n  [Part 3b] Shallow (1 hidden layer), 20 training points")
    res_shallow_20 = run_experiment(
        ShallowReLU, widths, n_train=20, n_seeds=n_seeds,
        epochs=epochs, lr=lr, label="Shallow-20"
    )

    plot_error_vs_width(
        {"Shallow, 200 pts": res_shallow_200,
         "Shallow,  20 pts": res_shallow_20},
        title    = "Problem 3b — Effect of Training Data Size",
        filename = "p3_data_size.png"
    )

    # ── Full summary 
    plot_error_vs_width(
        {"Shallow (1 layer), 200 pts": res_shallow_200,
         "Deep   (2 layers), 200 pts": res_deep_200,
         "Shallow (1 layer),  20 pts": res_shallow_20},
        title    = "Problem 3 — Full Comparison",
        filename = "p3_full_comparison.png"
    )

    print("""

    DISCUSSION NOTES                                            
 
    Part 3:                                                     
     • As width ↑, error ↓ (more neurons = more expressive).   
       Very narrow nets (width=10) struggle with the sharp      
       discontinuity in the derivative at x=0.                  
     • Std deviation drops as width grows: wider nets are       
    more robust to weight initialisation.                    
                                                                
   Part 3a (shallow vs deep):                                  
     • Deep nets often reach lower error with the same total    
       parameters — each layer composes simpler features.       
     • The extra layer helps capture the fast cos(10x) piece.   
                                                                
    Part 3b (200 vs 20 training pts):                           
     • With only 20 points the network sees too few samples     
     of fast oscillations → high estimation error.            
    • Error has much higher variance (large std) because       
       20 random draws vary greatly.                            
     • Illustrates the bias-variance trade-off.                 
 
    """)


if __name__ == "__main__":
    main()