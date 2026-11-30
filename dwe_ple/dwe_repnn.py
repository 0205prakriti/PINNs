"""Experiment 1c - RepNN tensor-product network: two 1-D sub-networks (x and t), Hadamard product, linear head.
NOTE: the exact solution is rank-1 separable, sin(pi x) g(t), which this architecture represents natively.
Say so when comparing against the non-separable networks."""
import torch
import torch.nn as nn
import dwe_common as C

NU_S = 10.0   # std of the first-layer weights W1 ~ N(0, NU_S); large values start the net high-frequency


class RepNN1DFirstLayer(nn.Module):
    """z1 = W1 * (x + b1_tilde), output tanh(z1); x: (batch,1), W1, b1_tilde: (m,)."""
    def __init__(self, m, nu_s=NU_S):
        super().__init__()
        self.W1 = nn.Parameter(torch.empty(m))
        self.b1_tilde = nn.Parameter(torch.empty(m))
        with torch.no_grad():
            self.W1.normal_(0.0, nu_s)
            self.b1_tilde.uniform_(-1.0, 1.0)

    def forward(self, x):
        return torch.tanh(self.W1.unsqueeze(0) * (x + self.b1_tilde.unsqueeze(0)))


class RepNN1DSubnetwork(nn.Module):
    def __init__(self, m=64, hidden_layers=4, p_out=64, nu_s=NU_S):
        super().__init__()
        self.first_layer = RepNN1DFirstLayer(m, nu_s=nu_s)
        layers = []
        for _ in range(hidden_layers):
            layers += [nn.Linear(m, m), nn.Tanh()]
        layers += [nn.Linear(m, p_out)]
        self.rest = nn.Sequential(*layers)

    def forward(self, x_1d):
        return self.rest(self.first_layer(x_1d))


def make_net():
    class PINN_RepNN_Tensor(nn.Module):
        def __init__(self, p=64):
            super().__init__()
            self.sub_x = RepNN1DSubnetwork(p_out=p)
            self.sub_t = RepNN1DSubnetwork(p_out=p)
            self.final = nn.Linear(p, 1)
            with torch.no_grad():
                self.final.weight.normal_(0.0, p ** -0.5)
                self.final.bias.zero_()

        def forward(self, x, t):                 # x, t in [0,1] -> normalised to [-1,1]
            return self.final(self.sub_x(2.0 * x - 1.0) * self.sub_t(2.0 * t - 1.0))
    return PINN_RepNN_Tensor()


if __name__ == "__main__":
    C.run_experiment("repnn", "RepNN tensor-product", make_net, "tab:pink")
