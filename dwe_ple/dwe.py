"""Experiment 1 - Tanh MLP baseline (6 hidden layers x 64). Run FIRST; other scripts compare against its JSON."""
import torch
import torch.nn as nn
import dwe_common as C


def make_net():
    class PINN(nn.Module):
        def __init__(self):
            super().__init__()
            layers = [nn.Linear(2, 64), nn.Tanh()]
            for _ in range(5):
                layers += [nn.Linear(64, 64), nn.Tanh()]
            layers += [nn.Linear(64, 1)]
            self.net = nn.Sequential(*layers)

        def forward(self, x, t):
            return self.net(torch.cat([x, t], dim=1))
    return PINN()


if __name__ == "__main__":
    C.run_experiment("tanh", "Tanh MLP (6x64)", make_net, "tab:red")
