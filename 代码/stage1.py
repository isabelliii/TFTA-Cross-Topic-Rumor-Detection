# -*- coding: utf-8 -*-
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected, negative_sampling
from torch_geometric.data import Data
from sklearn.preprocessing import MinMaxScaler
import networkx as nx
from analyze_cascade import get_metadata

class DGI(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = GCNConv(15, 64)
        self.readout = nn.Linear(64, 64)

    def forward(self, x, edge_index):
        return self.readout(torch.relu(self.conv(x, edge_index)))

    def loss(self, pos_out, neg_out, E):
        dgi = -torch.mean(torch.log(torch.sigmoid(pos_out) + 1e-8)) - \
              torch.mean(torch.log(1 - torch.sigmoid(neg_out) + 1e-8))
        sparsity = 0.1 * torch.mean(torch.abs(E))
        ortho = 0.4 * torch.sum(torch.matmul(E.T, E) ** 2)
        reg = 0.2 * torch.sum(torch.pow(E, 2))
        return dgi + sparsity + ortho + reg

def extract_15_features(graph):
    meta = get_metadata(graph)
    n = len(graph.nodes())

    # ====================== 1. Local Features (7) ======================
    deg = np.array([graph.degree(i) for i in graph.nodes()])
    pr  = np.array(list(nx.pagerank(graph).values()))
    katz = np.array(list(nx.katz_centrality(graph).values()))
    u_fe = np.array(meta['num_followees_list'])
    u_fr = np.array(meta['num_followers_list'])
    u_eg = np.array(meta['engagement_list'])
    u_age = np.array(meta['accountage_list'])
    local_features = np.vstack([deg, pr, katz, u_fe, u_fr, u_eg, u_age]).T

    # ====================== 2. Global Features (6) ======================
    size = float(n)
    max_d = max(nx.shortest_path_length(graph, source=0).values()) if n > 1 else 0
    max_b = max(len(list(graph.successors(i))) for i in graph.nodes())
    vir = meta.get('virality', 0)
    r_fe = np.log1p(meta['num_followees_list'][0] or 0)
    r_fr = np.log1p(meta['num_followers_list'][0] or 0)
    global_features = np.array([size, max_d, max_b, vir, r_fe, r_fr])

    # ====================== 3. Temporal Features (2) ======================
    uu_vals = sorted(meta['uu2time'].values())
    uu_time = np.mean(uu_vals) if uu_vals else 0
    rr = sum(1 for t in uu_vals if t <= 7200) / len(uu_vals) if uu_vals else 0
    temporal_features = np.array([uu_time, rr])

    # ====================== 拼接 ======================
    global_tiled = np.tile(global_features, (n, 1))
    temporal_tiled = np.tile(temporal_features, (n, 1))
    feats = np.hstack([local_features, global_tiled, temporal_tiled])

    return MinMaxScaler().fit_transform(feats)

if __name__ == "__main__":
    with open('graphs_data-summary.pkl', 'rb') as f:
        graphs = pickle.load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    matrices = []

    for idx, (g, _, _) in enumerate(graphs):
        edge_index = torch.tensor(list(g.edges()), dtype=torch.long).t().contiguous().to(device)
        edge_index = to_undirected(edge_index)

        X_np = extract_15_features(g)
        x = torch.tensor(X_np, dtype=torch.float).to(device)
        data = Data(x=x, edge_index=edge_index)

        model = DGI().to(device)
        opt = optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(80):
            model.train()
            opt.zero_grad()

            pos_out = model(data.x, data.edge_index)
            neg_edge = negative_sampling(edge_index, num_nodes=data.num_nodes, num_neg_samples=data.num_edges)
            neg_out = model(data.x, neg_edge)

            # 计算 E
            Xn = torch.tensor(X_np, dtype=torch.float).to(device)
            Xn = (Xn - Xn.min(0)[0]) / (Xn.max(0)[0] - Xn.min(0)[0] + 1e-8)
            H = model(data.x, data.edge_index).detach()
            Hn = H / (H.norm(dim=1, keepdim=True) + 1e-8)
            E = (Xn.T @ Hn)

            loss = model.loss(pos_out.mean(dim=1), neg_out.mean(dim=1), E)
            loss.backward()
            opt.step()

            if epoch % 20 == 0:
                print(f"Cascade {idx} Epoch {epoch} loss: {loss.item():.4f}")

        # 保存最终 E
        with torch.no_grad():
            H = model(data.x, data.edge_index)
            Xn = (Xn - Xn.min(0)[0]) / (Xn.max(0)[0] - Xn.min(0)[0] + 1e-8)
            Hn = H / (H.norm(dim=1, keepdim=True) + 1e-8)
            E_final = (Xn.T @ Hn).cpu().numpy()
        matrices.append(E_final)

    mean_E = np.mean(matrices, axis=0)
    np.save('combined_explanation_matrix_15summary.npy', mean_E)
    print(f"Stage 1 完成！Mean E shape: {mean_E.shape}")