"""Experiment 1b - SIREN (same depth/width as the tanh net)."""
import os
import numpy as np
import torch
import torch.nn as nn
import dwe_common as C

# First-layer frequency. 30 is the SIREN-paper default for image fitting; this target is smooth
# (sin(pi x) * decaying g(t)), so try 1-5 as well:  DWE_SIREN_W0=3 python dwe_siren.py
W0_FIRST = float(os.environ.get("DWE_SIREN_W0", 30.0))


class SineLayer(nn.Module):
    """sin(w0 * Linear(x)) with the SIREN initialisation (Sitzmann et al. 2020)."""
    def __init__(self, in_f, out_f, is_first=False, w0=30.0):
        super().__init__()
        self.w0 = w0
        self.linear = nn.Linear(in_f, out_f)
        with torch.no_grad():
            bound = 1.0 / in_f if is_first else np.sqrt(6.0 / in_f) / w0
            self.linear.weight.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.w0 * self.linear(x))


def make_net():
    class PINN_SIREN(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer1 = SineLayer(2, 64, is_first=True, w0=W0_FIRST)
            self.hidden = nn.ModuleList([SineLayer(64, 64, w0=1.0) for _ in range(5)])
            self.out = nn.Linear(64, 1)
            with torch.no_grad():
                bound = np.sqrt(6.0 / 64) / 30.0
                self.out.weight.uniform_(-bound, bound)

        def forward(self, x, t):
            h = self.layer1(torch.cat([x, t], dim=1))
            for layer in self.hidden:
                h = layer(h)
            return self.out(h)
    return PINN_SIREN()


if __name__ == "__main__":
    C.run_experiment("siren", f"SIREN (w0_first={W0_FIRST:g})", make_net, "tab:green")
