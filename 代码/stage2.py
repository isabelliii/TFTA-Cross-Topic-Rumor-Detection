import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool
from torch_geometric.data import Data
import numpy as np

# ====================== 权重计算 ======================
E = np.load('combined_explanation_matrix_15summary.npy')
w_t^i = np.mean(E, axis=1)
w_t_norm = (w_t^i - w_t^i.min()) / (w_t^i.max() - w_t^i.min() + 1e-8)
w_global_scalar = float(np.mean(w_t_norm))

w_t = torch.tensor(w_t_norm, dtype=torch.float).cuda()
w_global = torch.tensor(w_global_scalar, dtype=torch.float).cuda()

print(f"w_global (scalar) = {w_global.item():.6f}")
print(f"w_t shape = {w_t.shape}")

# ====================== GRL ======================
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x
    @staticmethod
    def backward(ctx, grad_output):
        return -grad_output

# ====================== 预调整 ======================
def pre_tune_features(x, edge_index, tau_times, w_t, w_global, beta=0.5):
    local_n = x[:, 0:3]
    local_u = x[:, 3:7]
    global_f = x[:, 7:13]
    temporal = x[:, 13:15]

    # Global & Temporal
    XG_prime = global_f * w_t[7:13].unsqueeze(0)
    XT_prime = temporal * w_t[13:15].unsqueeze(0)

    # Local_n (Eq.16)
    row, col = edge_index
    local_n_msg = local_n[row] * w_t[0:3].unsqueeze(0)
    local_n_agg = torch.zeros_like(local_n)
    local_n_agg.index_add_(0, col, local_n_msg)

    # Local_u (Eq.17)
    local_u_msg = local_u[row] * w_t[3:7].unsqueeze(0)
    if tau_times is not None:
        t_src = tau_times[row]
        t_dst = tau_times[col]
        tau_edge = 1.0 / (torch.abs(t_src - t_dst) + 1e-8)
        local_u_msg = local_u_msg * tau_edge.unsqueeze(-1)
    local_u_agg = torch.zeros_like(local_u)
    local_u_agg.index_add_(0, col, local_u_msg)

    local_agg = torch.cat([local_n_agg, local_u_agg], dim=1)
    xintra = torch.cat([local_agg, XG_prime, XT_prime], dim=1)

    xinter = x * w_global
    x_prime = beta * xintra + (1 - beta) * xinter
    return x_prime

# ====================== 模型 ======================
class TimeAwareGATv2(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = GATv2Conv(15, 128, return_attention_weights=True)
        self.conv2 = GATv2Conv(128, 128)
        self.fc1 = nn.Linear(128, 64)
        self.fc_veracity = nn.Linear(64, 2)
        self.fc_topic = nn.Linear(64, 7)
        self.beta = nn.Parameter(torch.tensor(0.5))
        self.delta = nn.Parameter(torch.tensor(0.5))

    def forward(self, x_prime, edge_index, batch, tau_times=None):
        out1, (edge_idx, alpha) = self.conv1(x_prime, edge_index)
        x = F.elu(out1)

        if tau_times is not None:
            src, dst = edge_idx
            t_src = tau_times[src]
            t_dst = tau_times[dst]
            tau_edge = 1.0 / (torch.abs(t_src - t_dst) + 1e-8)
            tau_edge = tau_edge / (tau_edge.max() + 1e-8)
            alpha = self.delta * alpha.squeeze(-1) + (1 - self.delta) * tau_edge
        else:
            alpha = alpha.squeeze(-1)

        x = F.elu(self.conv2(x, edge_index))
        x = global_mean_pool(x, batch)
        x = F.elu(self.fc1(x))

        veracity = F.log_softmax(self.fc_veracity(x), dim=-1)
        topic = F.log_softmax(self.fc_topic(GRL.apply(x)), dim=-1)
        return veracity, topic


def compute_loss(ov, y, ot, ty, gamma=0.01):
    return F.nll_loss(ov, y) + gamma * F.nll_loss(ot, ty)


def build_tau_full(meta):
    if 'uu2time' not in meta or not meta['uu2time']:
        return None
    n = len(meta['uu2time'])
    if n <= 1:
        return None
    times_list = [meta['uu2time'].get(i, 0.0) for i in range(n)]
    return torch.tensor(times_list, dtype=torch.float, device='cuda')