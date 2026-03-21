# TFTA: Cross-Topic Rumor Detection with Time-Aware Attention

**数据来源**：原始数据来自 Vosoughi et al. (2018) Science。如需完整数据集，请联系原作者。
## 文件说明
- `stage1_dgi.py`：Stage 1（生成 Interpretable Matrix）
- `stage2_tfta.py`：Stage 2（完整 TFTA 模型）
- `run_full_experiment.py`：5 次实验（输出 mean±std）


## 两个阶段伪代码
**Algorithm 1: Stage 1 – Unsupervised Feature Representation & Interpretable Matrix**  
Input：每个 cascade 的图 G（节点 + 边）、15 维原始特征 X
Output：combined_E.npy（解释矩阵，形状 [15, 64]）

for each cascade graph G:
    extract 15-dimensional node features X
    compute node embeddings
        H = GCN(X)
    generate corrupted features
        X̃ = corruption(X)
    compute embeddings
        H̃ = GCN(X̃)
    compute contrastive loss
    compute interpretable matrix
        E = normalize(X)^T normalize(H)
    optimize
        L = L_con + αL_sparse + βL_ortho + γL_reg
end
combined_E = mean(E)


**Algorithm 2: Stage 2 – Topic-Adaptive Tuning & Time-Aware GATv2**  
Input：15 维 X、解释矩阵 E、τij 时间差矩阵、7 个 topic label
Output：veracity 预测 + mean±std（Acc/F1）

compute feature importance
    w = mean(E)
for each cascade graph:
    reweight node features
        X' = X ⊙ w
    compute time difference weights τ
    propagate with GATv2
    graph pooling
    veracity prediction
    topic adversarial learning (GRL)
    optimize
        L = L_veracity + γ L_topic