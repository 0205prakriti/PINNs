"""Experiment 1d - KAN-only network (KAN layers everywhere, widths 2-32-32-1)."""
import torch
import torch.nn as nn
import dwe_common as C


class KANOnlyNet(nn.Module):
    """Inputs mapped [0,1] -> [-1,1]. The spline grid is fixed on [-1,1]; hidden activations are not
    bounded, so `diagnostics` reports the fraction of hidden pre-activations that fall outside it
    (there the spline terms are zero and only the GELU base branch is active)."""
    def __init__(self, widths=(2, 32, 32, 1)):
        super().__init__()
        self.layers = nn.ModuleList(C.KANLayer(a, b) for a, b in zip(widths[:-1], widths[1:]))

    def forward(self, x, t):
        h = torch.cat([2 * x - 1, 2 * t - 1], dim=1)
        for layer in self.layers:
            h = layer(h)
        return h

    @torch.no_grad()
    def diagnostics(self, x, t):
        h = torch.cat([2 * x - 1, 2 * t - 1], dim=1)
        out = {}
        for i, layer in enumerate(self.layers):
            if i > 0:
                out[f"layer{i}_frac_outside_grid"] = round(float(((h < -1) | (h > 1)).double().mean()), 4)
            h = layer(h)
        return out


def make_net():
    return KANOnlyNet()


if __name__ == "__main__":
    C.run_experiment("kan_only", "KAN-only (2-32-32-1)", make_net, "tab:blue")
