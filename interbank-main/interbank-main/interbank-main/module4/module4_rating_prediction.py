"""
模块四：基于异常检测结果的评级预测模块

实现目标（对应设计文档中的“高优先级”部分）：
1. 调用模块一 / 模块二 / 模块三，构造多源融合节点特征
   - 基础财务特征（6维）：来自模块一的特征分组配置（特征组均值）
   - 异常检测特征（约 8~10 维）：来自模块一融合结果 + 各 Agent 结果
   - 可选增强特征：
       - 语义不一致度分数（模块二）
       - 评级下降风险分数或传播风险分数（模块三）
2. 使用 GAT 作为评级预测模型（与基线模型架构一致）
3. 提供单季度训练 / 测试脚本接口，便于与 GCN / GAT 等模型对比实验

说明：
- 为了先跑通端到端流程，本文件实现的是“基础版模块四”，优先覆盖：
  - 特征融合主干逻辑
  - GAT 模型结构
  - 单季度训练 + 评估
- 时序特征 / 更丰富的网络结构特征 / 更复杂的训练策略可以在此基础上逐步扩展。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report
from sklearn.utils.class_weight import compute_class_weight
from torch_geometric.nn import GATConv


# ----------------------------
#  数据与上游模块接口封装
# ----------------------------


def _ensure_torch_device() -> torch.device:
    """返回当前可用的 torch 设备。"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _get_project_root() -> str:
    """根据当前文件位置推断项目根目录。"""
    import os

    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 当前文件在 module4 目录下，根目录是其上一级
    project_root = os.path.dirname(current_dir)
    return project_root


def load_temporal_data_for_quarter(year: int, quarter: int, num_quarters: int = 3):
    """
    使用模块一的数据预处理器，加载指定季度的时序数据。

    返回：
        preprocessor: DataPreprocessor 实例
        temporal_data: {
            'node_features': [np.ndarray, ...]  # 长度=num_quarters，每个 [N, 70]
            'adjacency_matrices': [np.ndarray, ...]  # 长度=num_quarters，每个 [N, N]
            'ratings': [np.ndarray or None, ...]  # 长度=num_quarters
            'node_ids': List[int]  # 长度 N
        }
    """
    import sys
    import os

    project_root = _get_project_root()
    # 确保可以 import module1
    sys.path.insert(0, project_root)
    sys.path.insert(0, os.path.join(project_root, "module1"))

    from module1.data_preprocessing import DataPreprocessor

    preprocessor = DataPreprocessor(
        data_path=None,  # 使用相对路径（与其它模块保持一致）
        imputation_method="knn",
        normalize_method="zscore",
        n_neighbors=5,
    )

    temporal_data = preprocessor.prepare_temporal_data(
        start_year=year,
        start_quarter=quarter,
        num_quarters=num_quarters,
    )
    return preprocessor, temporal_data


def run_module1_module2_module3_pipeline(
    year: int,
    quarter: int,
    num_quarters: int = 3,
    verbose: bool = True,
    attack_rate: float = 0.0,
):
    """
    运行模块一 / 模块二 / 模块三，返回它们在指定季度上的输出。

    该函数基本复用了各模块中 demo 脚本的调用方式，只是封装成可复用接口。

    返回：
        preprocessor: DataPreprocessor
        temporal_data: 时序数据（同 load_temporal_data_for_quarter）
        module1_out: 模块一 MultiAgentDetector 的输出字典
        module2_out: 模块二 LLMSemanticConsistencyModule 的输出字典
        module3_out: 模块三 Module3SpatioTemporalRiskAnalyzer 的输出对象
    """
    import os
    import sys

    project_root = _get_project_root()
    sys.path.insert(0, project_root)
    sys.path.insert(0, os.path.join(project_root, "module1"))
    sys.path.insert(0, os.path.join(project_root, "module2"))
    sys.path.insert(0, os.path.join(project_root, "module3"))

    from module1.data_preprocessing import DataPreprocessor
    from module1.module1_agent_detection_new import MultiAgentDetector as M1Detector
    from module2.module2_semantic_consistency import (
        LLMSemanticConsistencyModule as Module2Semantic,
    )
    from module3.module3_spatiotemporal_risk import (
        Module3SpatioTemporalRiskAnalyzer,
    )

    # 1) 加载时序数据（attack_rate>0 时从 datasets/nodes{attack_rate}/、edges{attack_rate}/ 读攻击数据）
    preprocessor = DataPreprocessor(
        data_path=None,
        imputation_method="knn",
        normalize_method="zscore",
        n_neighbors=5,
        attack_rate=attack_rate,
    )
    if verbose:
        print(f"数据路径: {preprocessor.data_path}")

    temporal = preprocessor.prepare_temporal_data(
        start_year=year,
        start_quarter=quarter,
        num_quarters=num_quarters,
    )

    # 评级列表（每个季度一份）
    ratings_list = temporal.get("ratings", [])
    if ratings_list is not None and len(ratings_list) >= num_quarters:
        ratings_t_minus_2 = ratings_list[-3]
        ratings_t_minus_1 = ratings_list[-2]
        ratings_t = ratings_list[-1]
    else:
        ratings_t_minus_2 = None
        ratings_t_minus_1 = None
        ratings_t = (
            ratings_list[-1]
            if ratings_list is not None and len(ratings_list) > 0
            else None
        )

    # 2) 模块一：多智能体异常检测
    if verbose:
        print("\n=== 运行模块一（异常检测） ===")

    m1 = M1Detector(
        degree_change_threshold=1.0,
        neighbor_overlap_threshold=0.25,
        min_degree=3,
        min_confidence=0.6,
        correlation_deviation_sigma=2.0,
        rating_jump_threshold=2,
        financial_improvement_threshold=0.10,
        top_k=None,
        top_percent=0.12,
        agent2_history_file=os.path.join(project_root, "module1", "agent2_history.pkl"),
        verbose=verbose,
    )

    module1_out = m1.detect_anomalies(
        node_features_t_minus_2=temporal["node_features"][-3],
        node_features_t_minus_1=temporal["node_features"][-2],
        node_features_t=temporal["node_features"][-1],
        adj_t_minus_2=temporal["adjacency_matrices"][-3],
        adj_t_minus_1=temporal["adjacency_matrices"][-2],
        adj_t=temporal["adjacency_matrices"][-1],
        node_ids=temporal["node_ids"],
        feature_group_indices=preprocessor.feature_group_indices,
        ratings_t_minus_2=ratings_t_minus_2,
        ratings_t_minus_1=ratings_t_minus_1,
        ratings_t=ratings_t,
        compute_rewards=True,
    )

    # 3) 模块二：语义一致性精炼
    if verbose:
        print("\n=== 运行模块二（语义一致性精炼） ===")

    module2 = Module2Semantic(
        feature_group_indices=preprocessor.feature_group_indices,
        device="cpu",
    )

    module2_out = module2.refine_anomalies(
        module1_results=module1_out,
        node_features=temporal["node_features"][-1],
        adj_matrix=temporal["adjacency_matrices"][-1],
        node_ids=temporal["node_ids"],
        ratings=ratings_t,
    )

    # 4) 构造多季度评级序列供模块三使用
    #    这里沿用 module3._demo_run 的做法，保证与模块三调整总结文档兼容。
    if verbose:
        print("\n=== 为模块三准备多季度评级序列 ===")

    ratings_seq: List[np.ndarray] = []
    node_ids_check = temporal["node_ids"]
    start_year = year
    start_quarter = quarter

    for quarter_offset in range(num_quarters):
        # 计算目标季度（从 t-2 到 t）
        target_quarter = start_quarter - (num_quarters - 1 - quarter_offset)
        target_year = start_year
        while target_quarter < 1:
            target_quarter += 4
            target_year -= 1
        while target_quarter > 4:
            target_quarter -= 4
            target_year += 1

        try:
            node_df, _ = preprocessor.load_single_quarter_data(
                target_year, target_quarter
            )
            quarter_node_ids = node_df["index"].astype(int).tolist()
            if "rank_next_quarter" in node_df.columns:
                if set(quarter_node_ids) == set(node_ids_check):
                    quarter_ratings = node_df["rank_next_quarter"].values
                    node_id_to_rating = dict(
                        zip(quarter_node_ids, quarter_ratings)
                    )
                    ordered_ratings = np.array(
                        [node_id_to_rating.get(nid, np.nan) for nid in node_ids_check]
                    )
                    ratings_seq.append(ordered_ratings)
                else:
                    common_ids = list(
                        set(quarter_node_ids) & set(node_ids_check)
                    )
                    if common_ids:
                        node_id_to_rating = dict(
                            zip(
                                quarter_node_ids,
                                node_df["rank_next_quarter"].values,
                            )
                        )
                        ordered_ratings = np.array(
                            [
                                node_id_to_rating.get(nid, np.nan)
                                for nid in node_ids_check
                            ]
                        )
                        ratings_seq.append(ordered_ratings)
                    else:
                        ratings_seq.append(
                            ratings_t
                            if ratings_t is not None
                            else np.full(len(node_ids_check), np.nan)
                        )
            else:
                ratings_seq.append(
                    ratings_t
                    if ratings_t is not None
                    else np.full(len(node_ids_check), np.nan)
                )
        except Exception:
            ratings_seq.append(
                ratings_t
                if ratings_t is not None
                else np.full(len(node_ids_check), np.nan)
            )

    # 对齐长度
    if len(ratings_seq) != num_quarters:
        current_ratings = (
            ratings_t
            if ratings_t is not None
            else np.full(len(node_ids_check), np.nan)
        )
        while len(ratings_seq) < num_quarters:
            ratings_seq.append(current_ratings.copy())

    ratings_seq = [
        np.array(r) if r is not None else np.full(len(node_ids_check), np.nan)
        for r in ratings_seq
    ]

    # 5) 模块三：时空风险分析
    if verbose:
        print("\n=== 运行模块三（时空风险分析） ===")

    analyzer = Module3SpatioTemporalRiskAnalyzer(
        device="cpu",
        dgarp_steps=6,
        dgarp_alpha=0.6,
        topk=20,
        granger_max_lag=3,
        granger_p=0.05,
        stgcn_hidden=96,
    )

    module3_out = analyzer.run(
        module2_results=module2_out,
        node_ids=temporal["node_ids"],
        adj_t=temporal["adjacency_matrices"][-1],
        node_features_seq=temporal["node_features"],
        ratings_seq=ratings_seq,
        causal_feature_idx=26,  # 与模块三 demo 中保持一致
    )

    return preprocessor, temporal, module1_out, module2_out, module3_out


# ----------------------------
#  特征构造（基础版）
# ----------------------------


def _compute_group_means(
    feature_matrix: np.ndarray, feature_group_indices: Dict[str, List[int]]
) -> np.ndarray:
    """
    根据模块一中的 FEATURE_GROUPS 配置，对 6 大特征组取组内均值。

    返回：
        basic_features: [N, 6] 数组，列顺序按 group_name 排序。
    """
    num_nodes = feature_matrix.shape[0]
    group_names = [
        "asset_liability",
        "capital_adequacy",
        "loan_deposit",
        "profitability",
        "liquidity",
        "risk_indicators",
    ]
    basic_feats = []
    for g in group_names:
        idxs = feature_group_indices.get(g, [])
        if not idxs:
            basic_feats.append(np.zeros((num_nodes, 1), dtype=np.float32))
        else:
            vals = feature_matrix[:, idxs].mean(axis=1, keepdims=True)
            basic_feats.append(vals.astype(np.float32))
    return np.concatenate(basic_feats, axis=1)


def _build_anomaly_features(
    num_nodes: int,
    module1_out: Dict,
) -> np.ndarray:
    """
    从模块一的输出构造“异常检测特征”。

    设计（基础版，对应设计文档中的 8~10 维）：
    - is_anomaly (1): 是否被最终融合结果判为异常节点
    - anomaly_type_onehot (5): 结构度数 / 结构邻居 / 特征关联 / 时序评级跳跃 / mixed
    - fused_confidence (1): 融合后的置信度
    - per_agent_confidence (3): agent1 / agent2 / agent3 在该节点上的最大置信度
    """
    # 最终融合结果
    final_nodes: List[int] = module1_out.get("anomaly_nodes", []) or []
    final_types: List[str] = module1_out.get("anomaly_types", []) or []
    final_confs: List[float] = module1_out.get("confidence_scores", []) or []

    is_anomaly = np.zeros(num_nodes, dtype=np.float32)
    fused_conf = np.zeros(num_nodes, dtype=np.float32)

    # 统一的异常类型映射到 5 类 one-hot
    type_to_idx = {
        "structure_degree": 0,
        "structure_neighbor": 1,
        "feature_correlation": 2,
        "temporal_rating_jump": 3,
        "mixed": 4,
    }
    type_onehot = np.zeros((num_nodes, 5), dtype=np.float32)

    for idx, node_id in enumerate(final_nodes):
        if 0 <= node_id < num_nodes:
            is_anomaly[node_id] = 1.0
            if idx < len(final_confs):
                fused_conf[node_id] = float(final_confs[idx])
            if idx < len(final_types):
                t = final_types[idx]
                mapped = type_to_idx.get(t, None)
                if mapped is not None:
                    type_onehot[node_id, mapped] = 1.0

    # 各 Agent 的最大置信度
    per_agent_conf = np.zeros((num_nodes, 3), dtype=np.float32)
    agent_names = ["agent1", "agent2", "agent3"]
    agent_results: Dict[str, Dict] = module1_out.get("agent_results", {})

    for i, name in enumerate(agent_names):
        res = agent_results.get(name, {}) or {}
        nodes = res.get("anomaly_nodes", []) or []
        confs = res.get("confidence_scores", []) or []
        for j, nid in enumerate(nodes):
            if 0 <= nid < num_nodes:
                c = float(confs[j]) if j < len(confs) else 0.0
                if c > per_agent_conf[nid, i]:
                    per_agent_conf[nid, i] = c

    return np.concatenate(
        [
            is_anomaly.reshape(-1, 1),
            type_onehot,
            fused_conf.reshape(-1, 1),
            per_agent_conf,
        ],
        axis=1,
    )


def build_module4_features(
    preprocessor,
    temporal,
    module1_out: Dict,
    module2_out: Dict,
    module3_out,
    use_semantic: bool = True,
    use_risk: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    按照“模块四精简版方案”构造节点特征矩阵，并返回：
        X: [N, D] 节点特征
        y: [N] 标签（0-3，对应评级 1-4）
        edge_index: [2, E] 图边索引（用于 PyG / GAT）
    """
    node_features_t: np.ndarray = temporal["node_features"][-1]
    adj_t: np.ndarray = temporal["adjacency_matrices"][-1]
    ratings_list: List[Optional[np.ndarray]] = temporal.get("ratings", [])
    ratings_t = ratings_list[-1] if ratings_list else None

    if ratings_t is None:
        raise RuntimeError("当前季度缺少 rank_next_quarter 评级标签，无法训练模块四。")

    num_nodes = node_features_t.shape[0]

    # 1) 基础特征（6 维）
    basic_feats = _compute_group_means(
        node_features_t, preprocessor.feature_group_indices
    )  # [N, 6]

    # 2) 异常检测特征（约 10 维）
    anomaly_feats = _build_anomaly_features(num_nodes, module1_out)  # [N, 10]

    feature_blocks = [basic_feats, anomaly_feats]

    def _minmax1d(a: np.ndarray) -> np.ndarray:
        """将 1D 特征缩放到 [0,1]，避免尺度压制其他特征。"""
        a = np.asarray(a, dtype=np.float32)
        lo, hi = np.nanmin(a), np.nanmax(a)
        if hi > lo:
            a = (a - lo) / (hi - lo)
        else:
            a = np.zeros_like(a) if np.size(a) else a
        return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)

    # 3) 语义不一致度特征（1 维，可选）：归一化到 [0,1] 再接入，便于 GAT 学习其权重
    if use_semantic:
        sem_scores = np.asarray(
            module2_out.get("semantic_inconsistency_scores", [0.0] * num_nodes),
            dtype=np.float32,
        )
        if sem_scores.shape[0] != num_nodes:
            sem_scores = np.zeros(num_nodes, dtype=np.float32)
        else:
            sem_scores = _minmax1d(sem_scores)
        feature_blocks.append(sem_scores.reshape(-1, 1))

    # 4) 风险分数特征（1 维，可选）：归一化到 [0,1]，与语义特征尺度一致
    if use_risk:
        if getattr(module3_out, "rating_drop_risk_scores", None) is not None:
            risk_scores = np.asarray(
                module3_out.rating_drop_risk_scores, dtype=np.float32
            )
        else:
            risk_scores = np.asarray(module3_out.all_risk_scores, dtype=np.float32)

        if risk_scores.shape[0] == num_nodes:
            risk_scores = _minmax1d(risk_scores)
            feature_blocks.append(risk_scores.reshape(-1, 1))

    X = np.concatenate(feature_blocks, axis=1).astype(np.float32)  # [N, D]

    # 标签：rank_next_quarter 取值一般为 1~4，这里转为 0~3
    y_raw = ratings_t.astype(np.int64)
    y = y_raw - 1  # 1~4 -> 0~3

    # 构造 PyG 所需 edge_index
    # 使用 adj_t > 0 的位置作为无向边
    src, dst = np.nonzero(adj_t > 0)
    # 保证是 numpy int64
    edge_index = np.vstack([src.astype(np.int64), dst.astype(np.int64)])

    return X, y, edge_index


# ----------------------------
#  GAT 评级预测模型
# ----------------------------


class RatingPredictionGAT(nn.Module):
    """
    图注意力网络（GAT）评级预测模型。

    结构参考“模块四设计评估报告”中的建议：
        - 第一层：GATConv(input_dim → hidden_dim, heads=num_heads, concat=True)
        - 第二层：GATConv(hidden_dim * num_heads → num_classes, heads=1)
        - 激活：ReLU
        - Dropout: 0.2
        - 输出：log_softmax，用于配合 NLLLoss / CrossEntropyLoss

    可选：semantic_col / risk_col 为语义、风险特征列索引时，对对应列做可学习缩放，
    便于模型在“语义有用”时放大、在“语义添乱”时缩小，从而 Full 在消融中更稳定优于 w/o Semantic。
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_classes: int = 4,
        dropout: float = 0.2,
        semantic_col: int | None = None,
        risk_col: int | None = None,
    ):
        super().__init__()
        self.semantic_col = semantic_col
        self.risk_col = risk_col
        if semantic_col is not None:
            self.semantic_scale = nn.Parameter(torch.tensor(1.0))
        if risk_col is not None:
            self.risk_scale = nn.Parameter(torch.tensor(1.0))
        self.gat1 = GATConv(
            in_channels=input_dim,
            out_channels=hidden_dim,
            heads=num_heads,
            dropout=dropout,
            concat=True,
        )
        self.gat2 = GATConv(
            in_channels=hidden_dim * num_heads,
            out_channels=num_classes,
            heads=1,
            dropout=dropout,
            concat=False,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # 用乘因子构造缩放后的特征，避免对 x 或 x 的视图做 in-place 赋值导致 backward 报错；
        # 乘子用 1 + (scale-1)*one_hot 形式，保证梯度能回传到 semantic_scale/risk_scale
        if self.semantic_col is not None or self.risk_col is not None:
            mult = torch.ones(1, x.size(1), device=x.device, dtype=x.dtype)
            if self.semantic_col is not None:
                one_hot = F.one_hot(
                    torch.tensor(self.semantic_col, device=x.device), x.size(1)
                ).float().unsqueeze(0)
                mult = mult + (self.semantic_scale - 1) * one_hot
            if self.risk_col is not None:
                one_hot = F.one_hot(
                    torch.tensor(self.risk_col, device=x.device), x.size(1)
                ).float().unsqueeze(0)
                mult = mult + (self.risk_scale - 1) * one_hot
            x = x * mult
        x = self.gat1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.gat2(x, edge_index)
        return F.log_softmax(x, dim=1)


# ----------------------------
#  训练与评估流程（单季度）
# ----------------------------


@dataclass
class TrainingConfig:
    # 默认超参：适度加强容量与训练量，整体提升准确率（尤其早期年份）
    lr: float = 0.005
    weight_decay: float = 1e-4
    epochs: int = 300
    hidden_dim: int = 256
    num_heads: int = 8
    dropout: float = 0.25
    train_ratio: float = 0.7  # 前 70% 节点作为训练集
    seed: int = 2024  # 随机种子，复现与多跑取平均


def train_single_quarter_model(
    X: np.ndarray,
    y: np.ndarray,
    edge_index: np.ndarray,
    cfg: TrainingConfig,
    semantic_col: int | None = None,
    risk_col: int | None = None,
) -> Tuple[RatingPredictionGAT, Dict]:
    """
    使用单季度数据训练 GAT 模型，并返回模型与评估结果。

    说明：
    - 为保持与基线训练脚本简单一致，此处使用“前 N * train_ratio 个节点”作为训练集，
      剩余作为测试集。后续可以根据需要替换为更严格的时序划分策略。
    """
    seed = getattr(cfg, "seed", None)
    if seed is not None:
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    device = _ensure_torch_device()

    num_nodes = X.shape[0]
    num_features = X.shape[1]
    num_classes = int(y.max()) + 1

    # 划分训练 / 测试
    split_idx = int(num_nodes * cfg.train_ratio)
    train_idx = np.arange(split_idx, dtype=np.int64)
    test_idx = np.arange(split_idx, num_nodes, dtype=np.int64)

    x_tensor = torch.from_numpy(X).to(device)
    y_tensor = torch.from_numpy(y).to(device)
    edge_index_tensor = torch.from_numpy(edge_index).long().to(device)

    model = RatingPredictionGAT(
        input_dim=num_features,
        hidden_dim=cfg.hidden_dim,
        num_heads=cfg.num_heads,
        num_classes=num_classes,
        dropout=cfg.dropout,
        semantic_col=semantic_col,
        risk_col=risk_col,
    ).to(device)

    # 类别不平衡：使用加权 NLLLoss（不做 reduce，后续配合样本权重手动求平均）
    class_weights = compute_class_weight(
        class_weight="balanced", classes=np.unique(y), y=y
    )
    class_weights_tensor = torch.tensor(
        class_weights, dtype=torch.float32, device=device
    )
    criterion = nn.NLLLoss(weight=class_weights_tensor, reduction="none")

    # 若存在语义特征列，则用语义分数构造样本权重：语义越异常，训练时权重略大
    sample_weight = None
    if semantic_col is not None and 0 <= semantic_col < num_features:
        with torch.no_grad():
            sem_scores = x_tensor[:, semantic_col].clamp(min=0.0)  # [0,1] 语义分数
            # 将 [0,1] 映射到 [1, 1.5]，多数节点≈1，仅对少数高语义异常节点放大损失
            sample_weight = 1.0 + 0.5 * sem_scores
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    model.train()
    for epoch in range(cfg.epochs):
        optimizer.zero_grad()
        out = model(x_tensor, edge_index_tensor)  # [N, C]
        loss_vec = criterion(out[train_idx], y_tensor[train_idx])  # [N_train]
        if sample_weight is not None:
            loss = (loss_vec * sample_weight[train_idx]).mean()
        else:
            loss = loss_vec.mean()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 50 == 0 or epoch == 0:
            with torch.no_grad():
                pred = out.argmax(dim=1)
                train_acc = (
                    (pred[train_idx] == y_tensor[train_idx]).float().mean().item()
                )
                test_acc = (
                    (pred[test_idx] == y_tensor[test_idx]).float().mean().item()
                )
            print(
                f"[Epoch {epoch+1:03d}] "
                f"loss={loss.item():.4f} "
                f"train_acc={train_acc:.4f} "
                f"test_acc={test_acc:.4f}"
            )

    # 最终评估
    model.eval()
    with torch.no_grad():
        out = model(x_tensor, edge_index_tensor)
        pred = out.argmax(dim=1).cpu().numpy()
        y_true = y_tensor.cpu().numpy()
        y_pred = pred

        acc = accuracy_score(y_true[test_idx], y_pred[test_idx])
        report = classification_report(
            y_true[test_idx], y_pred[test_idx], digits=4
        )

    metrics = {
        "accuracy": acc,
        "classification_report": report,
        "y_true": y_true,
        "y_pred": y_pred,
        "train_idx": train_idx,
        "test_idx": test_idx,
    }
    return model, metrics


# ----------------------------
#  命令行入口
# ----------------------------


def main():
    parser = argparse.ArgumentParser(
        description="模块四：基于异常检测结果的评级预测（GAT）"
    )
    parser.add_argument("--year", type=int, default=2022, help="目标年份")
    parser.add_argument("--quarter", type=int, default=1, help="目标季度 (1-4)")
    parser.add_argument(
        "--epochs", type=int, default=300, help="训练轮数（默认 300）"
    )
    # 一些关键训练超参数，便于做消融 / 调参
    parser.add_argument(
        "--lr",
        type=float,
        default=0.005,
        help="学习率（默认 0.005）",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="L2 正则系数 weight_decay（默认 1e-4）",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=256,
        help="GAT 隐层维度（默认 256）",
    )
    parser.add_argument(
        "--num-heads",
        type=int,
        default=8,
        help="GAT 注意力头数（默认 8）",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.25,
        help="Dropout 概率（默认 0.25）",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="训练集占比（默认 0.7，对应前 0.7*N 节点作为训练集）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2024,
        help="随机种子（默认 2024），用于复现",
    )
    parser.add_argument(
        "--no-semantic",
        action="store_true",
        help="禁用模块二的语义不一致度特征",
    )
    parser.add_argument(
        "--no-risk",
        action="store_true",
        help="禁用模块三的风险分数特征",
    )
    parser.add_argument(
        "--attack-rate",
        type=float,
        default=0.0,
        help="攻击率，>0 时从 datasets/nodes{attack_rate}/、edges{attack_rate}/ 读攻击数据（需先运行 attack_methods/attack.py 生成）",
    )
    args = parser.parse_args()

    year = args.year
    quarter = args.quarter
    use_semantic = not args.no_semantic
    use_risk = not args.no_risk
    attack_rate = args.attack_rate

    print(
        f"\n==== 模块四：评级预测（GAT） | {year}Q{quarter} | "
        f"use_semantic={use_semantic}, use_risk={use_risk}, attack_rate={attack_rate} ====\n"
    )

    if attack_rate > 0:
        # 攻击模式需要 num_quarters=3 个季度的数据：前两个季度 + 当前季度
        num_quarters = 3
        required = []
        for i in range(num_quarters):
            q = quarter - (num_quarters - 1 - i)
            y = year
            while q < 1:
                q += 4
                y -= 1
            while q > 4:
                q -= 4
                y += 1
            required.append((y, q))
        from pathlib import Path
        root = Path(_get_project_root())
        nodes_dir = root / "datasets" / ("nodes" + str(attack_rate))
        missing = [f"{y}Q{q}" for (y, q) in required if not (nodes_dir / f"{y}Q{q}.csv").exists()]
        if missing:
            print(
                "[提示] 攻击模式需要以下季度的攻击数据，当前缺失:",
                ", ".join(missing),
            )
            print("  请在项目根目录依次执行（生成后再运行本脚本）：")
            for (y, q) in required:
                print(f"    python methods/credit_rating_under_attack/attack_methods/attack.py --year {y} --Q {q} --attack_rate {attack_rate}")
            print()
        else:
            print(f"[提示] 攻击数据已就绪: {', '.join(f'{y}Q{q}' for (y, q) in required)}\n")

    # 运行上游三模块，拿到所有中间结果
    preprocessor, temporal, m1_out, m2_out, m3_out = run_module1_module2_module3_pipeline(
        year=year,
        quarter=quarter,
        num_quarters=3,
        verbose=True,
        attack_rate=attack_rate,
    )

    # 构造模块四的输入特征
    X, y, edge_index = build_module4_features(
        preprocessor=preprocessor,
        temporal=temporal,
        module1_out=m1_out,
        module2_out=m2_out,
        module3_out=m3_out,
        use_semantic=use_semantic,
        use_risk=use_risk,
    )

    print(f"特征矩阵形状: {X.shape}, 标签形状: {y.shape}")

    # 语义/风险列索引：按实际特征维度来，避免 risk 未拼接时仍设 risk_col=17 导致越界
    n_feat = X.shape[1]
    if n_feat == 18:
        semantic_col, risk_col = 16, 17
    elif n_feat == 17:
        if use_semantic and use_risk:
            semantic_col, risk_col = 16, None  # 实际只拼了语义，风险未拼
        elif use_semantic:
            semantic_col, risk_col = 16, None
        elif use_risk:
            semantic_col, risk_col = None, 16
        else:
            semantic_col, risk_col = None, None
    else:
        semantic_col, risk_col = None, None

    # 训练 GAT 模型（超参数可通过命令行覆盖默认值）
    cfg = TrainingConfig(
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        dropout=args.dropout,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )
    model, metrics = train_single_quarter_model(
        X, y, edge_index, cfg,
        semantic_col=semantic_col,
        risk_col=risk_col,
    )

    print("\n==== 测试集评估结果 ====")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print("\nClassification report (label 0~3 对应评级 1~4):")
    print(metrics["classification_report"])

    # 将结果追加写入 CSV（含低评级 C+D 准确率/召回率/F1），便于与 GCN/GAT/TGAR 低评级表对齐
    try:
        from sklearn.metrics import f1_score, precision_recall_fscore_support
        import os
        import csv

        y_true = metrics["y_true"]
        y_pred = metrics["y_pred"]
        test_idx = metrics["test_idx"]
        y_t = y_true[test_idx]
        y_p = y_pred[test_idx]
        macro_f1 = f1_score(y_t, y_p, average="macro")

        # 低评级 C+D：label 2=评级C, label 3=评级D，与 build_low_rating_excel 定义一致
        precision, recall, f1, support = precision_recall_fscore_support(
            y_t, y_p, labels=[0, 1, 2, 3], zero_division=0
        )
        class_metrics = {i: {"precision": precision[i], "recall": recall[i], "f1": f1[i], "support": support[i]} for i in range(4)}
        s2, s3 = class_metrics[2]["support"], class_metrics[3]["support"]
        r2, r3 = class_metrics[2]["recall"], class_metrics[3]["recall"]
        f2, f3 = class_metrics[2]["f1"], class_metrics[3]["f1"]
        support_cd = s2 + s3
        if support_cd > 0:
            low_rating_accuracy = (r2 * s2 + r3 * s3) / support_cd
            low_rating_recall = (r2 + r3) / 2.0
            low_rating_f1 = (f2 + f3) / 2.0
        else:
            low_rating_accuracy = low_rating_recall = low_rating_f1 = None

        # 模型名称中标记是否使用语义 / 风险特征
        variant = "Module4"
        if not use_semantic:
            variant += "_noSemantic"
        if not use_risk:
            variant += "_noRisk"

        results_dir = os.path.join(_get_project_root(), "results")
        os.makedirs(results_dir, exist_ok=True)
        csv_path = os.path.join(results_dir, "module4_results.csv")

        header = ["year", "quarter", "attack_rate", "model", "accuracy", "macro_f1", "low_rating_accuracy", "low_rating_recall", "low_rating_f1"]
        new_row = [year, quarter, attack_rate, variant, float(metrics["accuracy"]), float(macro_f1)]
        if low_rating_accuracy is not None:
            new_row.extend([round(low_rating_accuracy, 4), round(low_rating_recall, 4), round(low_rating_f1, 4)])
        else:
            new_row.extend(["", "", ""])

        try:
            import pandas as pd
            if os.path.exists(csv_path):
                m4 = pd.read_csv(csv_path)
                for c in ["low_rating_accuracy", "low_rating_recall", "low_rating_f1"]:
                    if c not in m4.columns:
                        m4[c] = ""
                new_df = pd.DataFrame([dict(zip(header, new_row))])
                m4 = pd.concat([m4, new_df], ignore_index=True)
                m4.to_csv(csv_path, index=False, encoding="utf-8")
            else:
                with open(csv_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(header)
                    writer.writerow(new_row)
        except Exception:
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
                    writer.writerow(header)
                writer.writerow(new_row)

        # 将 classification report 追加写入文本，便于与 classification_report_*Q*.txt 同目录
        report_path = os.path.join(results_dir, "module4_classification_report_{}Q{}.txt".format(year, quarter))
        with open(report_path, "a", encoding="utf-8") as rf:
            rf.write("\nModule4 epochs {} attack_rate {}\n".format(args.epochs, attack_rate))
            rf.write(metrics["classification_report"])
            rf.write("\n")
    except Exception as e:  # 安全兜底，不影响主流程
        print(f"[WARN] 写入 module4_results.csv 失败: {e}")


if __name__ == "__main__":
    main()

