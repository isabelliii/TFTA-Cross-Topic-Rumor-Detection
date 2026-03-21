import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool
from torch_geometric.data import Data
import numpy as np

# ====================== 权重计算 ======================
E = np.load('combined_explanation_matrix_15summary.npy')

w_t_raw = np.mean(E, axis=1)                  
w_t_norm = (w_t_raw - w_t_raw.min()) / (w_t_raw.max() - w_t_raw.min() + 1e-8)
w_global_scalar = float(np.mean(w_t_norm))

w_t = torch.tensor(w_t_norm, dtype=torch.float).cuda()
w_global = torch.tensor(w_global_scalar, dtype=torch.float).cuda()

print(f"w_global (scalar, after min-max avg) = {w_global.item():.6f}")
print(f"w_t shape = {w_t.shape} (topic-specific, normalized)")

# ====================== GRL ======================
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x
    @staticmethod
    def backward(ctx, grad_output):
        return -grad_output

# ====================== 模型（修复版） ======================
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

    def forward(self, x, edge_index, batch, tau_times=None):
        # Topic-Adaptive Tuning（标量 w_global）
        x_intra = x * w_t.unsqueeze(0)
        x_inter = x * w_global
        x = self.beta * x_intra + (1 - self.beta) * x_inter

        # 第一层 GATv2
        out1, (edge_idx, alpha) = self.conv1(x, edge_index)
        x_temp = F.elu(out1) 

        # 时间感知注意力
        if tau_times is not None:
            src, dst = edge_idx
            t_src = tau_times[src]
            t_dst = tau_times[dst]
            tau_edge = 1.0 / (torch.abs(t_src - t_dst) + 1e-8)
            tau_edge = tau_edge / (tau_edge.max() + 1e-8)
            alpha = self.delta * alpha.squeeze(-1) + (1 - self.delta) * tau_edge
        else:
            alpha = alpha.squeeze(-1)

        x = torch.zeros_like(x_temp)
        for src, dst, a in zip(edge_idx[0], edge_idx[1], alpha):
            x[src] += a * x_temp[dst]
        x = x / (alpha.sum(dim=0, keepdim=True) + 1e-8)  

        # 第二层（正常 GATv2）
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
    times = torch.tensor(times_list, dtype=torch.float, device='cuda')
    return times