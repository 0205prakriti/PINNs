"""Experiment 1e - Hybrid: tanh MLP hidden layers (2-32-32) + KAN output layer."""
import torch
import torch.nn as nn
import dwe_common as C


class HybridNet(nn.Module):
    """tanh outputs lie in (-1,1), which matches the KAN spline grid range exactly."""
    def __init__(self, hidden=(32, 32)):
        super().__init__()
        dims = (2,) + tuple(hidden)
        self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        for l in self.hidden:
            nn.init.xavier_normal_(l.weight)
            nn.init.zeros_(l.bias)
        self.kan_out = C.KANLayer(dims[-1], 1)

    def forward(self, x, t):
        h = torch.cat([x, t], dim=1)
        for l in self.hidden:
            h = torch.tanh(l(h))
        return self.kan_out(h)


def make_net():
    return HybridNet()


if __name__ == "__main__":
    C.run_experiment("hybrid", "Hybrid (Tanh + KAN last)", make_net, "tab:purple")
