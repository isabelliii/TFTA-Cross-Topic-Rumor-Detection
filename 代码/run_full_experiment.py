import random
import numpy as np
import torch
import pickle
from torch_geometric.utils import to_undirected
from torch_geometric.data import Data, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from analyze_cascade import get_metadata
from stage1_dgi import extract_15_features
from stage2_tfta import TimeAwareGATv2, compute_loss, build_tau_full, pre_tune_features, w_t, w_global

def run_5_times():
    with open('graphs_data-summary.pkl', 'rb') as f:
        graphs = pickle.load(f)

    accs, f1s = [], []
    for seed in range(5):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        data_list = []
        for g, ver, top in graphs:
            edge = torch.tensor(list(g.edges()), dtype=torch.long).t()
            edge = to_undirected(edge)
            X_np = extract_15_features(g)
            x = torch.tensor(X_np, dtype=torch.float)
            meta = get_metadata(g)
            tau_full = build_tau_full(meta)

            # ★★★ 关键：预计算调整后的特征（只做一次）
            x_prime = pre_tune_features(x, edge, tau_full, w_t, w_global, beta=0.5)

            d = Data(x=x_prime, edge_index=edge, y=torch.tensor([ver]),
                     topic_labels=torch.tensor([top]), tau=tau_full)
            data_list.append(d)

        train, test = train_test_split(data_list, test_size=0.2, 
                                       stratify=[d.y.item() for d in data_list])
        train_l = DataLoader(train, batch_size=32, shuffle=True)
        test_l = DataLoader(test, batch_size=32, shuffle=False)

        model = TimeAwareGATv2().cuda()
        opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

        for epoch in range(50):
            model.train()
            for b in train_l:
                b = b.cuda()
                opt.zero_grad()
                ov, ot = model(b.x, b.edge_index, b.batch, getattr(b, 'tau', None))
                loss = compute_loss(ov, b.y, ot, b.topic_labels)
                loss.backward()
                opt.step()

        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for b in test_l:
                b = b.cuda()
                ov, _ = model(b.x, b.edge_index, b.batch, getattr(b, 'tau', None))
                preds.append(ov.argmax(dim=1).cpu().numpy())
                labels.append(b.y.cpu().numpy())

        accs.append(accuracy_score(np.concatenate(labels), np.concatenate(preds)))
        f1s.append(f1_score(np.concatenate(labels), np.concatenate(preds), average='binary'))

    print(f"Final Result (Summary): Acc {np.mean(accs):.4f} ± {np.std(accs):.4f} | "
          f"F1 {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")

if __name__ == "__main__":
    run_5_times()