"""
模块三：时空图传播一致性分析

目标：
1) 时间维度（因果推断）：Granger 因果检验 + 简化SCM反事实
2) 空间维度（风险传播）：DGARP（Dynamic Graph Attention-based Risk Propagation）简化实现
3) 时空联合：简化版 STGCN，用于“连锁下滑/同步恶化”模式评分

说明：
- 该文件实现的是“可运行的工程化原型”，便于后续替换为更强的论文级实现。
- 为保证在当前仓库依赖下可运行，statsmodels/networkx 等依赖均为可选：
  若未安装，将跳过对应分析并给出warning。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------
# 可选依赖：statsmodels (Granger)
# ----------------------------
try:
    from statsmodels.tsa.stattools import grangercausalitytests  # type: ignore
except Exception:  # pragma: no cover
    grangercausalitytests = None


@dataclass
class GrangerResult:
    ok: bool
    tested_lags: List[int]
    pvalues_by_lag: Dict[int, float]
    best_lag: Optional[int]
    best_pvalue: Optional[float]
    note: str = ""


class GrangerCausalityAnalyzer:
    """
    Granger因果检验分析器
    
    功能：检验先行指标（如资本充足率、不良贷款率）是否对评级下调具有显著的因果效应
    原理：如果x的历史值能够显著预测y的当前值（在控制y的历史值后），则认为x Granger导致y
    
    输入序列约定：
    - x: 先行指标（例如资本充足率、NPL等）随时间的序列 shape: [T]
    - y: 结果变量（例如评级下调信号）随时间的序列 shape: [T]
    
    输出：
    - p值 < 0.05：存在显著因果效应
    - p值 >= 0.05：无显著因果效应
    """

    def __init__(self, max_lag: int = 3, pvalue_threshold: float = 0.05):
        """
        初始化Granger因果检验器
        
        参数:
            max_lag: 最大滞后阶数（默认3，即检验滞后1-3季度的影响）
            pvalue_threshold: p值阈值（默认0.05，即5%显著性水平）
        """
        self.max_lag = max_lag
        self.pvalue_threshold = pvalue_threshold

    def test(self, x: np.ndarray, y: np.ndarray) -> GrangerResult:
        """
        执行Granger因果检验
        
        参数:
            x: 先行指标序列（例如资本充足率的时间序列）
            y: 结果变量序列（例如评级下调信号的时间序列）
            
        返回:
            GrangerResult对象，包含检验结果和p值信息
        """
        # 检查是否安装了statsmodels库
        if grangercausalitytests is None:
            return GrangerResult(
                ok=False,
                tested_lags=[],
                pvalues_by_lag={},
                best_lag=None,
                best_pvalue=None,
                note="statsmodels未安装，跳过Granger检验。可选：pip install statsmodels",
            )

        # 确保输入是一维数组
        x = np.asarray(x).reshape(-1)
        y = np.asarray(y).reshape(-1)

        # ⭐ 修复：降低数据要求，至少需要max_lag+1个数据点（而不是max_lag+2）
        # 这样可以支持3个季度的数据（max_lag=2时）或4个季度的数据（max_lag=3时）
        min_required_len = max(self.max_lag + 1, 3)  # 至少需要3个数据点
        if len(x) != len(y) or len(x) < min_required_len:
            return GrangerResult(
                ok=False,
                tested_lags=[],
                pvalues_by_lag={},
                best_lag=None,
                best_pvalue=None,
                note=f"序列长度不足或长度不一致（当前{len(x)}，需要至少{min_required_len}），跳过Granger检验。",
            )

        # ⭐ 修复：先处理NaN值，再计算effective_max_lag
        # 检查并处理NaN值
        valid_mask = ~(np.isnan(x) | np.isnan(y))
        
        # 移除NaN值
        x_clean = x[valid_mask]
        y_clean = y[valid_mask]
        
        # 如果移除NaN后数据不足，直接返回
        if len(x_clean) < 3:
            return GrangerResult(
                ok=False,
                tested_lags=[],
                pvalues_by_lag={},
                best_lag=None,
                best_pvalue=None,
                note=f"移除NaN后数据长度不足（当前{len(x_clean)}，需要至少3个），无法进行Granger检验。",
            )
        
        # ⭐ 修复：statsmodels的grangercausalitytests要求至少max_lag+2个观测值
        # 基于清理后的数据长度计算effective_max_lag
        # 公式：effective_max_lag = min(self.max_lag, len(x_clean) - 2)
        # 但至少需要1个滞后阶数才能进行检验
        # ⭐ 修复：确保effective_max_lag至少为1，如果数据充足
        effective_max_lag = min(self.max_lag, max(1, len(x_clean) - 2))
        
        # ⭐ 修复：检查数据方差，如果方差太小，无法进行Granger检验
        if np.std(x_clean) < 1e-6 or np.std(y_clean) < 1e-6:
            return GrangerResult(
                ok=False,
                tested_lags=[],
                pvalues_by_lag={},
                best_lag=None,
                best_pvalue=None,
                note=f"数据方差太小（x方差={np.std(x_clean):.6f}，y方差={np.std(y_clean):.6f}），无法进行Granger检验。",
            )
        
        # ⭐ 修复：statsmodels的grangercausalitytests要求至少max_lag+2个观测值
        # 如果数据不足，尝试降低effective_max_lag
        min_required_len = effective_max_lag + 2  # statsmodels要求至少max_lag+2个数据点
        
        # 如果计算出的effective_max_lag < 1，说明数据不足，直接返回
        if effective_max_lag < 1 or len(x_clean) < min_required_len:
            # ⭐ 修复：如果数据不足，尝试降低effective_max_lag
            if len(x_clean) >= 3:
                # 至少可以尝试max_lag=1（需要3个数据点：max_lag+2=1+2=3）
                effective_max_lag_new = 1
                if len(x_clean) >= effective_max_lag_new + 2:  # 至少3个数据点
                    effective_max_lag = effective_max_lag_new  # 降低max_lag到1
                else:
                    return GrangerResult(
                        ok=False,
                        tested_lags=[],
                        pvalues_by_lag={},
                        best_lag=None,
                        best_pvalue=None,
                        note=f"数据长度不足（当前{len(x_clean)}，statsmodels要求至少max_lag+2=3，实际需要至少3个数据点），无法进行Granger检验。",
                    )
            else:
                return GrangerResult(
                    ok=False,
                    tested_lags=[],
                    pvalues_by_lag={},
                    best_lag=None,
                    best_pvalue=None,
                    note=f"数据长度不足（当前{len(x_clean)}，statsmodels要求至少max_lag+2={effective_max_lag+2}，实际需要至少{effective_max_lag+2}个数据点），无法进行Granger检验。",
                )
        
        # statsmodels输入格式：二维数组 [T, 2]，列顺序为 [y, x]
        # 表示检验 x 是否 Granger 导致 y
        data = np.column_stack([y_clean, x_clean]).astype(float)
        
        # ⭐ 修复：statsmodels的grangercausalitytests实际上要求至少max_lag+2个数据点
        # 但内部检查时，如果数据长度刚好等于max_lag+2，可能会报错
        # 所以我们需要确保数据长度至少为max_lag+3，或者降低max_lag
        # ⭐ 修复：如果数据长度刚好等于max_lag+2，降低max_lag到1
        if len(x_clean) == effective_max_lag + 2 and effective_max_lag > 1:
            # 数据长度刚好等于max_lag+2，降低max_lag到1（需要3个数据点）
            effective_max_lag = 1
        
        # ⭐ 修复：添加try-except捕获statsmodels的内部错误
        # ⭐ 修复：如果仍然失败，尝试降低max_lag
        try:
            out = grangercausalitytests(data, maxlag=effective_max_lag, verbose=False)
        except ValueError as e:
            # 如果statsmodels仍然报错，尝试降低max_lag
            error_msg = str(e)
            if "Insufficient observations" in error_msg or "Maximum allowable lag is 0" in error_msg:
                # 尝试降低max_lag到1
                if len(x_clean) >= 3 and effective_max_lag > 1:
                    try:
                        out = grangercausalitytests(data, maxlag=1, verbose=False)
                        effective_max_lag = 1  # 更新effective_max_lag
                    except ValueError as e2:
                        return GrangerResult(
                            ok=False,
                            tested_lags=[],
                            pvalues_by_lag={},
                            best_lag=None,
                            best_pvalue=None,
                            note=f"Granger检验失败：{error_msg}（数据长度={len(x_clean)}，尝试max_lag=1也失败：{str(e2)}）。",
                        )
                else:
                    return GrangerResult(
                        ok=False,
                        tested_lags=[],
                        pvalues_by_lag={},
                        best_lag=None,
                        best_pvalue=None,
                        note=f"Granger检验失败：{error_msg}（数据长度={len(x_clean)}，effective_max_lag={effective_max_lag}，需要至少{effective_max_lag+2}个数据点）。",
                    )
            else:
                return GrangerResult(
                    ok=False,
                    tested_lags=[],
                    pvalues_by_lag={},
                    best_lag=None,
                    best_pvalue=None,
                    note=f"Granger检验失败：{error_msg}（数据长度={len(x_clean)}，effective_max_lag={effective_max_lag}）。",
                )

        # 提取各滞后阶数的p值
        pvals: Dict[int, float] = {}
        for lag, res in out.items():
            # 使用ssr_ftest（残差平方和F检验）的p值作为判断标准
            pvals[lag] = float(res[0]["ssr_ftest"][1])

        # 找到p值最小的滞后阶数（最显著的因果关系）
        best_lag = min(pvals, key=lambda k: pvals[k]) if pvals else None
        best_p = pvals[best_lag] if best_lag is not None else None
        # 判断是否存在显著因果关系（p值 < 阈值）
        ok = bool(best_p is not None and best_p < self.pvalue_threshold)

        # ⭐ 修复：如果检验成功运行但没有检测到显著因果关系，设置note说明原因
        if not ok and best_p is not None:
            note = f"检验已成功运行，但未检测到显著因果关系（最佳p值={best_p:.4f}，阈值={self.pvalue_threshold}）。可能原因：1) 数据时间跨度不足；2) 变量间因果关系不显著；3) 需要更多历史数据。"
        elif not ok:
            note = "检验已成功运行，但无法提取p值。"
        else:
            note = ""  # 如果检测到显著因果关系，note为空

        return GrangerResult(
            ok=ok,
            tested_lags=sorted(pvals.keys()),
            pvalues_by_lag=pvals,
            best_lag=best_lag,
            best_pvalue=best_p,
            note=note,
        )


@dataclass
class SCMResult:
    ok: bool
    factual_pred: Optional[float]
    counterfactual_pred: Optional[float]
    delta: Optional[float]
    note: str = ""


class SimpleSCM:
    """
    简化的结构因果模型（SCM）/反事实分析器
    
    功能：进行反事实推断，回答"如果某个指标改变，结果会如何变化"的问题
    例如："如果银行X的资本充足率未下降，其评级会降低吗？"
    
    实现方法：
    - 使用Ridge回归拟合因果关系：y = w^T x + b
    - 反事实推断：固定其他变量，仅干预某个指标到指定水平，观察y的变化
    
    注意：这是工程占位实现，用于支撑"反事实问句"流程与接口。
    后续可替换为更复杂的非线性SCM模型。
    """

    def __init__(self, l2: float = 1e-3):
        """
        初始化SCM模型
        
        参数:
            l2: Ridge回归的正则化系数（L2正则化，防止过拟合）
        """
        self.l2 = l2
        self.w: Optional[np.ndarray] = None  # 回归权重
        self.b: float = 0.0  # 偏置项

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        if X.ndim != 2 or X.shape[0] != y.shape[0]:
            raise ValueError("X/y形状不匹配")

        # Ridge closed-form: w = (X^T X + l2 I)^-1 X^T y
        XtX = X.T @ X
        reg = self.l2 * np.eye(X.shape[1])
        w = np.linalg.solve(XtX + reg, X.T @ y)  # [D,1]
        self.w = w.reshape(-1)
        self.b = float(np.mean(y - (X @ w)))

    def predict(self, x: np.ndarray) -> float:
        if self.w is None:
            raise RuntimeError("SCM未fit")
        x = np.asarray(x, dtype=float).reshape(-1)
        return float(x @ self.w + self.b)

    def counterfactual(self, x: np.ndarray, intervene_idx: int, intervene_value: float) -> SCMResult:
        """
        执行反事实推断
        
        参数:
            x: 当前观测的特征向量
            intervene_idx: 要干预的特征索引（例如资本充足率的索引）
            intervene_value: 干预后的特征值（例如将资本充足率提高到某个水平）
            
        返回:
            SCMResult对象，包含：
            - factual_pred: 事实情况下的预测值（干预前）
            - counterfactual_pred: 反事实情况下的预测值（干预后）
            - delta: 预测值的变化量（counterfactual - factual）
            
        示例：
            如果资本充足率提高10%，评级会如何变化？
        """
        try:
            # 事实预测：使用当前特征值预测
            factual = self.predict(x)
            # 反事实预测：干预指定特征，保持其他特征不变
            x_cf = np.asarray(x, dtype=float).copy()
            x_cf[intervene_idx] = intervene_value
            cf = self.predict(x_cf)
            # 计算干预带来的变化
            return SCMResult(ok=True, factual_pred=factual, counterfactual_pred=cf, delta=cf - factual)
        except Exception as e:  # pragma: no cover
            return SCMResult(ok=False, factual_pred=None, counterfactual_pred=None, delta=None, note=str(e))


# ----------------------------
# 空间维度：DGARP（简化）
# ----------------------------
class DGARP(nn.Module):
    """
    动态图注意力风险传播模型（Dynamic Graph Attention-based Risk Propagation）
    
    功能：模拟风险在银行间网络中如何通过借贷关系传播
    
    核心机制：
    1. 使用Graph Attention Network (GAT)捕捉邻居节点对风险传播的不同影响权重
    2. 支持多跳风险传播（通过num_steps控制传播步数）
    3. 输出注意力权重矩阵，用于解释风险传播路径
    
    输入：
    - r0: 节点初始风险值（例如来自模块2的语义不一致度分数）
    - A: 邻接矩阵（银行间借贷关系，加权）
    
    输出：
    - rt: 传播后的风险值（考虑了网络传播效应）
    - attn: 注意力权重矩阵（用于解释风险传播路径）
    
    说明：
    - 这是简化实现，提供可运行的传播算子
    - 后续可替换为更复杂的可训练版本（包含LSTM/GRU处理历史模式）
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_steps: int = 5,
        alpha: float = 0.7,
    ):
        """
        初始化DGARP模型
        
        参数:
            hidden_dim: 隐藏层维度（默认64）
            num_steps: 风险传播步数（默认5，表示最多5跳传播）
            alpha: 残差融合系数（默认0.7，越大越保留原风险，越小越依赖邻居传播）
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_steps = num_steps
        self.alpha = alpha

        self.lin_q = nn.Linear(1, hidden_dim)
        self.lin_k = nn.Linear(1, hidden_dim)
        self.lin_v = nn.Linear(1, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, r0: torch.Tensor, adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        参数:
            r0: [N] 或 [N,1] 初始风险（可来自模块2的语义不一致度/模块1置信度等）
            adj: [N,N] 邻接矩阵（权重已归一化到[0,1]更稳定）
        返回:
            r: [N] 传播后的风险
            attn: [N,N] 最后一步的注意力权重（用于解释传播路径）
        """
        if r0.ndim == 1:
            r = r0.unsqueeze(-1)  # [N,1]
        else:
            r = r0

        A = adj
        # ⭐ 修复：添加自连接，避免孤立节点导致nan
        # 为每个节点添加小的自连接权重（0.1），确保每个节点至少有一个连接
        identity = torch.eye(A.size(0), device=A.device, dtype=A.dtype) * 0.1
        A = A + identity
        # 重新归一化
        row_sum = A.sum(dim=1, keepdim=True) + 1e-8
        A = A / row_sum
        
        # mask：没有边的位置不给注意力
        mask = (A > 0).float()

        attn_last = torch.zeros_like(A)

        # 多步风险传播迭代
        for _ in range(self.num_steps):
            # 计算Query、Key、Value向量（用于注意力机制）
            q = self.lin_q(r)  # [N,H] Query：当前节点的查询向量
            k = self.lin_k(r)  # [N,H] Key：邻居节点的键向量
            v = self.lin_v(r)  # [N,H] Value：邻居节点的值向量

            # 计算注意力分数：q_i · k_j（衡量节点i对节点j的关注度）
            logits = (q @ k.T) / (self.hidden_dim ** 0.5)  # [N,N] 缩放点积注意力
            # 掩码处理：没有边连接的节点对，注意力设为负无穷（softmax后为0）
            logits = logits.masked_fill(mask == 0, float("-inf"))
            # Softmax归一化：每行归一化，得到i->j的影响权重
            attn = torch.softmax(logits, dim=1)  # [N,N]
            
            # ⭐ 修复：处理nan值（如果某行全为-inf，softmax会输出nan）
            if torch.isnan(attn).any():
                # 如果出现nan，使用单位矩阵（自连接）替代
                identity_matrix = torch.eye(attn.size(0), device=attn.device, dtype=attn.dtype)
                attn = torch.where(torch.isnan(attn), identity_matrix, attn)

            # 将邻接矩阵的权重纳入传播强度（元素乘）
            # 这样可以同时考虑注意力权重和实际的借贷关系强度
            attn = attn * A
            # 重新归一化（确保每行的权重和为1）
            row_sum = attn.sum(dim=1, keepdim=True) + 1e-8
            attn = attn / row_sum

            # 聚合邻居节点的风险信息（加权平均）
            agg = attn @ v  # [N,H] 聚合后的邻居风险表征
            # 通过输出层得到新的风险值
            # ⭐ 修复：使用sigmoid而不是直接输出，确保值域在[0,1]范围内
            r_new = torch.sigmoid(self.out(torch.tanh(agg)))  # [N,1] sigmoid确保值域在[0,1]

            # 残差融合：结合原始风险和传播后的风险
            # alpha越大越保留原风险，越小越依赖邻居传播
            r = self.alpha * r + (1 - self.alpha) * r_new
            attn_last = attn  # 保存最后一步的注意力矩阵（用于解释传播路径）

        # ⭐ 修复：处理最终输出中的nan值和负数
        if torch.isnan(r).any():
            r = torch.where(torch.isnan(r), r0.unsqueeze(-1) if r0.ndim == 1 else r0, r)
        
        # ⭐ 修复：确保输出在[0,1]范围内，避免负数
        r = torch.clamp(r, 0.0, 1.0)

        return r.squeeze(-1), attn_last


# ----------------------------
# 时空联合：简化 STGCN
# ----------------------------
class STGCNBlock(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3):
        super().__init__()
        self.temp_conv = nn.Conv1d(in_channels, hidden_channels, kernel_size, padding=kernel_size // 2)
        self.fc = nn.Linear(hidden_channels, hidden_channels)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        x: [N, C, T]
        adj: [N, N]
        """
        # 图卷积：每个时间步单独做邻居聚合（简化）
        N, C, T = x.shape
        A = adj
        deg = A.sum(dim=1, keepdim=True) + 1e-8
        A_norm = A / deg

        x_g = []
        for t in range(T):
            xt = x[:, :, t]  # [N,C]
            xt = A_norm @ xt  # [N,C]
            x_g.append(xt.unsqueeze(-1))
        x_g = torch.cat(x_g, dim=-1)  # [N,C,T]

        # 时间卷积：Conv1d expects [N, C, T]
        h = torch.relu(self.temp_conv(x_g))  # [N,H,T]
        # 输出映射：对时间维做平均池化得到节点表征
        h_pool = h.mean(dim=-1)  # [N,H]
        return torch.relu(self.fc(h_pool))  # [N,H]


class SimpleSTGCN(nn.Module):
    """
    简化的时空图卷积网络（Spatio-Temporal Graph Convolutional Network）
    
    功能：融合时序依赖和空间邻域信息，检测"连锁下滑"等异常模式
    
    原理：
    - 空间维度：图卷积聚合邻居节点的信息
    - 时间维度：时序卷积捕捉时间序列的依赖关系
    - 联合建模：同时考虑节点在时间和空间上的变化模式
    
    输出：每个节点的"连锁下滑"模式评分（分数越高表示越可能存在连锁下滑风险）
    """
    
    def __init__(self, in_channels: int, hidden_channels: int = 64, kernel_size: int = 3):
        """
        初始化STGCN模型
        
        参数:
            in_channels: 输入通道数（通常为1，表示单变量时间序列）
            hidden_channels: 隐藏层通道数（默认64）
            kernel_size: 时序卷积核大小（默认3，表示考虑3个时间步的依赖）
        """
        super().__init__()
        self.block = STGCNBlock(in_channels, hidden_channels, kernel_size)
        self.out = nn.Linear(hidden_channels, 1)  # 输出层：将隐藏表征映射为评分

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
            x: 输入时序数据 (shape: [N, C, T])，N=节点数，C=通道数，T=时间步数
            adj: 邻接矩阵 (shape: [N, N])
            
        返回:
            每个节点的连锁下滑模式评分 (shape: [N])
        """
        h = self.block(x, adj)  # [N,H] 提取时空特征
        # ⭐ 修复：使用sigmoid确保输出在[0,1]范围内，避免负数
        y = torch.sigmoid(self.out(h)).squeeze(-1)  # [N] 输出评分，sigmoid确保[0,1]
        return y


# ----------------------------
# 模块三主入口
# ----------------------------
@dataclass
class Module3Output:
    high_risk_source_nodes: List[int]
    risk_scores: List[float]
    attn_matrix: Optional[np.ndarray]
    granger_summary: Dict[str, Any]
    scm_summary: Dict[str, Any]
    stgcn_scores: Optional[List[float]]
    all_risk_scores: Optional[np.ndarray] = None
    # ⭐ 新增：评级预测相关字段
    rating_drop_risk_scores: Optional[np.ndarray] = None  # 每个节点的评级下降风险分数（0-1）
    rating_change_prediction: Optional[np.ndarray] = None  # 基于风险传播的评级变化预测（-3到+3）
    causal_features_for_rating: Optional[Dict[str, Any]] = None  # 因果推断结果（用于特征提取）


class Module3SpatioTemporalRiskAnalyzer:
    """
    模块三主类：时空图传播一致性分析
    
    功能：评估异常节点的风险传播能力，提供系统性风险预警
    
    输入：
    - module2 输出：refined_anomaly_nodes（精炼后的异常节点）+ semantic_inconsistency_scores（语义不一致度分数）
    - 连续多个季度数据：node_features_list（节点特征序列）, adj_list（邻接矩阵序列）, ratings_list（评级序列，可选）

    输出：
    - high_risk_source_nodes: 高风险传播源节点列表（按风险分数排序）
    - risk_scores: 对应的风险分数
    - attn_matrix: 风险传播注意力矩阵（用于解释传播路径）
    - granger_summary: Granger因果检验结果摘要
    - scm_summary: SCM反事实推断结果摘要
    - stgcn_scores: STGCN连锁下滑模式评分（可选）
    """

    def __init__(
        self,
        device: str = "cpu",
        dgarp_steps: int = 6,
        dgarp_alpha: float = 0.6,
        topk: int = 20,
        granger_max_lag: int = 3,
        granger_p: float = 0.05,
        stgcn_hidden: int = 96,
    ):
        """
        初始化模块三分析器
        
        参数:
            device: 计算设备（'cpu' 或 'cuda'）
            dgarp_steps: DGARP风险传播步数（默认6，略增以加强传播）
            dgarp_alpha: DGARP残差融合系数（默认0.6，略降以更依赖图传播）
            topk: 返回前k个高风险源节点（默认20）
            granger_max_lag: Granger检验最大滞后阶数（默认3）
            granger_p: Granger检验p值阈值（默认0.05）
            stgcn_hidden: STGCN隐藏层维度（默认96，提升时序表征能力）
        """
        self.device = device
        self.topk = topk

        # 初始化各个子模块
        self.dgarp = DGARP(num_steps=dgarp_steps, alpha=dgarp_alpha).to(device)
        self.granger = GrangerCausalityAnalyzer(max_lag=granger_max_lag, pvalue_threshold=granger_p)
        self.scm = SimpleSCM()
        self.stgcn = SimpleSTGCN(in_channels=1, hidden_channels=stgcn_hidden).to(device)

    def run(
        self,
        module2_results: Dict,
        node_ids: List[int],
        adj_t: np.ndarray,
        node_features_seq: Optional[List[np.ndarray]] = None,
        ratings_seq: Optional[List[np.ndarray]] = None,
        causal_feature_idx: int = 26,  # 例如 Tier_1_Ratio 的索引（需根据feature_columns确认）
    ) -> Module3Output:
        N = len(node_ids)

        # 步骤1：构造初始风险 r0
        # 融合模块2的语义不一致度分数和精炼异常节点集合
        # 语义不一致度分数作为基础风险值，异常节点额外加分
        sem_scores = np.asarray(module2_results.get("semantic_inconsistency_scores", [0.0] * N), dtype=float)
        sem_scores = np.clip(sem_scores, 0.0, 1.0)  # 确保分数在[0,1]范围内

        # 获取模块2精炼后的异常节点集合
        refined = set(module2_results.get("refined_anomaly_nodes", []))
        r0 = sem_scores.copy()
        # ⭐ 修复：根据语义不一致度分数动态调整bonus，增加风险分数差异
        # 分数越高，bonus越大，确保异常节点明显更高
        if refined:
            bonus = np.zeros_like(r0)
            for i in refined:
                if 0 <= i < N:
                    # ⭐ 修复：增加bonus幅度，让高风险节点更明显
                    # 如果分数>0.4，bonus=0.4；如果分数>0.3，bonus=0.35；否则bonus=0.3
                    if sem_scores[i] > 0.4:
                        bonus[i] = 0.4  # 高分异常节点，更大的bonus（从0.3增加到0.4）
                    elif sem_scores[i] > 0.3:
                        bonus[i] = 0.35  # 中高分异常节点（从0.25增加到0.35）
                    else:
                        bonus[i] = 0.3  # 低分异常节点（从0.2增加到0.3）
            r0 = np.clip(r0 + bonus, 0.0, 1.0)  # 确保总分不超过1.0
        
        # ⭐ 修复：对初始风险进行非线性变换，放大差异
        # 使用平方根或平方来放大高风险节点的分数
        r0 = np.power(r0, 0.8)  # 0.8次方，放大高分节点的差异

        # 步骤2：DGARP风险传播
        # 将初始风险通过网络传播，考虑多跳传播效应
        # 输出传播后的风险分数和注意力矩阵（用于解释传播路径）
        adj = torch.tensor(adj_t, dtype=torch.float32, device=self.device)
        r0_t = torch.tensor(r0, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            r_final, attn = self.dgarp(r0_t, adj)
        risk_scores = r_final.detach().cpu().numpy()  # 传播后的风险分数
        attn_np = attn.detach().cpu().numpy()  # 注意力矩阵（解释传播路径）

        # 3) STGCN（简化）：如果有时间序列，就对每个节点输出一个“连锁下滑模式分数”
        stgcn_scores = None
        if node_features_seq is not None and len(node_features_seq) >= 3:
            # 取一个单变量序列作为输入通道：这里用语义不一致度随时间（没有则用0）
            # 若你希望更贴近论文，可换成关键财务指标/评级变化序列
            T = len(node_features_seq)
            # 用 “因果特征” 做单通道示例
            xs = []
            for t in range(T):
                ft = node_features_seq[t]
                if ft.shape[0] != N:
                    raise ValueError("node_features_seq中节点数不一致")
                xs.append(ft[:, causal_feature_idx].reshape(N, 1))
            x = np.stack(xs, axis=-1)  # [N,1,T]
            x_t = torch.tensor(x, dtype=torch.float32, device=self.device)
            with torch.no_grad():
                y = self.stgcn(x_t, adj)  # [N]
            stgcn_scores = y.detach().cpu().numpy().tolist()

        # 4) Granger/SCM：仅做“全网平均序列”的示例（避免每节点开销过大）
        granger_summary: Dict[str, Any] = {"ok": False, "note": "未提供序列数据或跳过"}
        scm_summary: Dict[str, Any] = {"ok": False, "note": "未提供序列数据或跳过"}

        if node_features_seq is not None and ratings_seq is not None and len(node_features_seq) == len(ratings_seq):
            T = len(node_features_seq)
            # ⭐ 修复：降低数据要求，至少3个季度即可（但结果可能不够可靠）
            # 注意：Granger检验内部会检查数据是否足够（至少max_lag+1个数据点）
            if T >= 3:
                # 聚合序列：x=全网平均先行指标，y=全网平均“评级下调信号”
                x_series = np.array([np.nanmean(node_features_seq[t][:, causal_feature_idx]) for t in range(T)])
                # y：用评级均值的负向变化近似“下调强度”
                y_raw = np.array([np.nanmean(ratings_seq[t]) for t in range(T)])
                # ⭐ 改进：y_series使用评级本身（而不是变化），因为Granger检验更适合检验x对y的预测能力
                # 如果使用评级变化，第一个值总是0，可能影响检验效果
                # 使用评级本身，但可以取负值（评级越低风险越高）或使用原始值
                # 方案1：使用评级本身（评级越低，风险越高，所以取负值）
                y_series = -y_raw  # 取负值，使得评级越低（数值越大），y越大（风险越高）
                # 方案2：如果评级数据范围不合适，可以标准化
                # y_series = (y_raw - np.nanmean(y_raw)) / (np.nanstd(y_raw) + 1e-6)
                
                # ⭐ 修复：确保x_series和y_series长度一致
                if len(x_series) != len(y_series):
                    min_len = min(len(x_series), len(y_series))
                    x_series = x_series[:min_len]
                    y_series = y_series[:min_len]
                
                # ⭐ 修复：处理NaN值（使用前向填充）
                if len(x_series) > 0 and np.isnan(x_series[0]):
                    first_valid_idx = np.where(~np.isnan(x_series))[0]
                    if len(first_valid_idx) > 0:
                        x_series[0] = x_series[first_valid_idx[0]]
                    else:
                        x_series[0] = 0.0
                if len(y_series) > 0 and np.isnan(y_series[0]):
                    first_valid_idx = np.where(~np.isnan(y_series))[0]
                    if len(first_valid_idx) > 0:
                        y_series[0] = y_series[first_valid_idx[0]]
                    else:
                        y_series[0] = 0.0
                
                for i in range(1, len(x_series)):
                    if np.isnan(x_series[i]):
                        x_series[i] = x_series[i-1]
                for i in range(1, len(y_series)):
                    if np.isnan(y_series[i]):
                        y_series[i] = y_series[i-1]

                # ⭐ 诊断：打印数据统计信息
                print(f"\n[Granger检验诊断] 数据统计:")
                print(f"  序列长度: {len(x_series)}")
                print(f"  x_series (先行指标)统计: 均值={np.nanmean(x_series):.4f}, 标准差={np.nanstd(x_series):.4f}, 范围=[{np.nanmin(x_series):.4f}, {np.nanmax(x_series):.4f}]")
                print(f"  y_series (评级下调)统计: 均值={np.nanmean(y_series):.4f}, 标准差={np.nanstd(y_series):.4f}, 范围=[{np.nanmin(y_series):.4f}, {np.nanmax(y_series):.4f}]")
                print(f"  x_series前5个值: {x_series[:5]}")
                print(f"  y_series前5个值: {y_series[:5]}")
                
                gr = self.granger.test(x_series, y_series)
                granger_summary = {
                    "ok": gr.ok,
                    "tested_lags": gr.tested_lags,
                    "pvalues_by_lag": gr.pvalues_by_lag,
                    "best_lag": gr.best_lag,
                    "best_pvalue": gr.best_pvalue,
                    "note": gr.note,
                }
                
                # ⭐ 诊断：打印检验结果详情
                if gr.tested_lags:
                    print(f"\n[Granger检验诊断] 各滞后阶数p值:")
                    for lag in sorted(gr.tested_lags):
                        pval = gr.pvalues_by_lag.get(lag, None)
                        print(f"  滞后{lag}季度: p值={pval:.4f}" if pval is not None else f"  滞后{lag}季度: p值=None")

            # SCM：用最后一段窗口拟合 y(t) ~ x(t) （示例）
            # 注意：这是“接口占位”，后续应换成更合理的特征集合与任务标签
            try:
                X = []
                y = []
                for t in range(T):
                    ft_mean = np.nanmean(node_features_seq[t], axis=0)
                    X.append(ft_mean)
                    y.append(np.nanmean(ratings_seq[t]))
                X = np.asarray(X, dtype=float)
                y = np.asarray(y, dtype=float)
                self.scm.fit(X, y)
                factual = self.scm.predict(X[-1])
                # ⭐ 修复：增加干预幅度，确保有显著变化
                # 如果特征值太小，使用绝对值增加而不是百分比
                base_value = X[-1][causal_feature_idx]
                # 检查权重，如果权重很小，需要更大的干预幅度
                weight = abs(self.scm.w[causal_feature_idx]) if self.scm.w is not None else 1.0
                if abs(base_value) < 1e-6:
                    # 如果特征值接近0，使用固定增量（根据权重调整）
                    # ⭐ 修复：增加固定增量，确保有显著变化
                    intervene_value = base_value + max(0.5, 1.0 / max(weight, 1e-6))
                else:
                    # 如果权重很小，需要更大的干预幅度
                    if weight < 0.01:
                        # ⭐ 修复：权重很小，使用更大的干预幅度（翻倍而不是1.5倍）
                        intervene_value = base_value * 2.0
                    else:
                        # ⭐ 修复：权重正常，提高50%（从30%提高到50%）
                        intervene_value = base_value * 1.5
                cf = self.scm.counterfactual(X[-1], intervene_idx=causal_feature_idx, intervene_value=intervene_value)
                scm_summary = {
                    "ok": True,
                    "factual_pred": factual,
                    "counterfactual": {
                        "ok": cf.ok,
                        "factual_pred": cf.factual_pred,
                        "counterfactual_pred": cf.counterfactual_pred,
                        "delta": cf.delta,
                        "note": cf.note,
                    },
                }
            except Exception as e:  # pragma: no cover
                scm_summary = {"ok": False, "note": str(e)}

        # 5) 选取高风险传播源节点
        # ⭐ 修复：处理nan值，如果有nan则使用原始风险值
        risk_scores_clean = np.where(np.isnan(risk_scores), r0, risk_scores)
        top_idx = np.argsort(-risk_scores_clean)[: self.topk].tolist()
        high_risk_source_nodes = [node_ids[i] for i in top_idx]
        top_scores = [float(risk_scores_clean[i]) for i in top_idx]

        # ⭐ 新增：计算评级预测相关特征
        rating_drop_risk_scores = None
        rating_change_prediction = None
        causal_features_for_rating = None

        # 6) 计算评级下降风险分数（综合多种风险信号）
        if ratings_seq is not None and len(ratings_seq) >= 2:
            rating_drop_risk_scores = self._calculate_rating_drop_risk(
                base_risk=r0,
                propagation_risk=risk_scores_clean,
                ratings_seq=ratings_seq,
                granger_summary=granger_summary,
                scm_summary=scm_summary
            )
            
            # 7) 预测评级变化方向
            rating_change_prediction = self._predict_rating_change(
                risk_scores=risk_scores_clean,
                ratings_seq=ratings_seq,
                granger_summary=granger_summary,
                scm_summary=scm_summary
            )

        # 8) 提取因果推断特征（用于模块四）
        causal_features_for_rating = self._extract_causal_features(
            granger_summary=granger_summary,
            scm_summary=scm_summary
        )

        return Module3Output(
            high_risk_source_nodes=high_risk_source_nodes,
            risk_scores=top_scores,
            attn_matrix=attn_np,
            granger_summary=granger_summary,
            scm_summary=scm_summary,
            stgcn_scores=stgcn_scores,
            all_risk_scores=risk_scores_clean,
            rating_drop_risk_scores=rating_drop_risk_scores,
            rating_change_prediction=rating_change_prediction,
            causal_features_for_rating=causal_features_for_rating,
        )

    def _calculate_rating_drop_risk(
        self,
        base_risk: np.ndarray,
        propagation_risk: np.ndarray,
        ratings_seq: List[np.ndarray],
        granger_summary: Dict[str, Any],
        scm_summary: Dict[str, Any],
    ) -> np.ndarray:
        """
        计算每个节点的评级下降风险分数
        
        综合多种风险信号：
        1. 基础风险（来自异常检测）
        2. 传播风险（来自DGARP）
        3. 历史评级变化风险
        4. 因果推断风险
        
        参数:
            base_risk: 基础风险分数（来自模块二的语义不一致度）
            propagation_risk: 传播后的风险分数（来自DGARP）
            ratings_seq: 评级序列（至少2个季度）
            granger_summary: Granger因果检验结果
            scm_summary: SCM反事实推断结果
            
        返回:
            rating_drop_risk: [N] 数组，值域[0, 1]，越高表示评级下降风险越大
        """
        N = len(base_risk)
        rating_drop_risk = np.zeros(N)
        
        # 1. 基础风险（30%权重）
        rating_drop_risk += 0.3 * base_risk
        
        # 2. 传播风险（30%权重）
        rating_drop_risk += 0.3 * propagation_risk
        
        # 3. 历史评级变化风险（20%权重）
        if len(ratings_seq) >= 2:
            # 计算每个节点的历史评级变化
            current_ratings = ratings_seq[-1]
            previous_ratings = ratings_seq[-2]
            
            # 如果评级下降（数值增加），风险增加
            rating_drops = np.maximum(0, current_ratings - previous_ratings)  # 只考虑下降
            # 归一化到[0, 1]（假设评级范围是1-4）
            historical_risk = np.clip(rating_drops / 3.0, 0.0, 1.0)
            rating_drop_risk += 0.2 * historical_risk
        
        # 4. 因果推断风险（20%权重）
        causal_risk = np.zeros(N)
        
        # ⭐ 改进：即使Granger检验不显著，如果p值接近阈值，仍可能有弱信号
        best_pvalue = granger_summary.get('best_pvalue', 1.0)
        if granger_summary.get('ok') and best_pvalue < 0.05:
            # 显著因果关系：因果强度 = 1 - pvalue
            causal_strength = 1.0 - best_pvalue
            causal_risk.fill(causal_strength * 0.1)
        elif best_pvalue is not None and best_pvalue < 0.3:
            # ⭐ 改进：弱信号（p值在0.1-0.3之间），使用降低的权重
            # 使用平滑函数：strength = max(0, (0.3 - pvalue) / 0.2) * 0.5
            weak_strength = max(0.0, (0.3 - best_pvalue) / 0.2) * 0.5
            causal_risk.fill(weak_strength * 0.05)  # 进一步降低权重
        
        # 如果SCM反事实推断显示干预效果显著，增加风险
        if scm_summary.get('ok'):
            cf = scm_summary.get('counterfactual', {})
            if cf.get('ok') and abs(cf.get('delta', 0)) > 0.1:
                # 如果干预后评级改善（delta < 0），说明当前风险较高
                scm_risk = min(abs(cf.get('delta', 0)) / 2.0, 1.0)  # 归一化
                causal_risk += scm_risk * 0.1
        
        rating_drop_risk += 0.2 * causal_risk
        
        # 归一化到[0, 1]
        rating_drop_risk = np.clip(rating_drop_risk, 0.0, 1.0)
        # 适度锐化：使高/低风险区分更明显，便于模块四利用（x^1.2 再归一化）
        r_min, r_max = rating_drop_risk.min(), rating_drop_risk.max()
        if r_max > r_min:
            rating_drop_risk = np.power(rating_drop_risk, 1.2)
            rating_drop_risk = (rating_drop_risk - rating_drop_risk.min()) / (rating_drop_risk.max() - rating_drop_risk.min() + 1e-8)
        rating_drop_risk = np.clip(rating_drop_risk, 0.0, 1.0)
        
        return rating_drop_risk

    def _predict_rating_change(
        self,
        risk_scores: np.ndarray,
        ratings_seq: List[np.ndarray],
        granger_summary: Dict[str, Any],
        scm_summary: Dict[str, Any],
    ) -> np.ndarray:
        """
        预测评级变化方向
        
        基于风险分数、历史趋势和因果推断，预测每个节点的评级变化
        
        参数:
            risk_scores: 风险分数（来自DGARP）
            ratings_seq: 评级序列（至少2个季度）
            granger_summary: Granger因果检验结果
            scm_summary: SCM反事实推断结果
            
        返回:
            rating_change_prediction: [N] 数组，值域[-3, +3]
            - 负数：评级下降（例如-2表示下降2级）
            - 正数：评级上升（例如+1表示上升1级）
            - 0：评级不变
        """
        N = len(risk_scores)
        rating_change_prediction = np.zeros(N)
        
        # 1. 基于风险分数预测（40%权重）
        # 风险越高，越可能降级（风险分数映射到[-2, 0]）
        risk_based_change = -risk_scores * 2.0
        rating_change_prediction += 0.4 * risk_based_change
        
        # 2. 基于历史趋势预测（30%权重）
        if len(ratings_seq) >= 2:
            current_ratings = ratings_seq[-1]
            previous_ratings = ratings_seq[-2]
            # 评级变化趋势（负数表示下降，正数表示上升）
            trend_change = previous_ratings - current_ratings  # 注意：评级数值增加表示降级
            # 限制在[-2, +2]范围内
            trend_change = np.clip(trend_change, -2.0, 2.0)
            rating_change_prediction += 0.3 * trend_change
        
        # 3. 基于因果推断预测（30%权重）
        causal_change = np.zeros(N)
        
        # 如果Granger检验检测到显著因果关系
        if granger_summary.get('ok') and granger_summary.get('best_pvalue', 1.0) < 0.05:
            # 如果检测到因果关系，预测评级下降
            causal_strength = 1.0 - granger_summary.get('best_pvalue', 0.05)
            # 均匀分配到所有节点（或根据节点特征分配）
            causal_change.fill(-causal_strength * 0.5)  # 预测下降
        
        # 如果SCM反事实推断显示干预效果显著
        if scm_summary.get('ok'):
            cf = scm_summary.get('counterfactual', {})
            if cf.get('ok'):
                delta = cf.get('delta', 0)
                # 如果干预后评级改善（delta < 0），说明当前评级会下降
                if delta < 0:
                    scm_change = min(abs(delta) / 2.0, 1.0) * (-1.0)  # 预测下降
                    causal_change += scm_change
        
        rating_change_prediction += 0.3 * causal_change
        
        # 限制在[-3, +3]范围内
        rating_change_prediction = np.clip(rating_change_prediction, -3.0, 3.0)
        
        return rating_change_prediction

    def _extract_causal_features(
        self,
        granger_summary: Dict[str, Any],
        scm_summary: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        提取因果推断特征（用于模块四的特征工程）
        
        参数:
            granger_summary: Granger因果检验结果
            scm_summary: SCM反事实推断结果
            
        返回:
            causal_features: 字典，包含各种因果推断特征
        """
        causal_features = {
            # Granger检验特征
            'has_granger_causality': False,
            'granger_lag': None,
            'granger_pvalue': None,
            'granger_strength': 0.0,  # 因果强度（1 - pvalue）
            
            # SCM反事实特征
            'scm_intervention_effect': 0.0,  # 干预效果（delta值）
            'scm_feature_importance': 0.0,  # 特征重要性（基于delta的绝对值）
            'scm_predicted_improvement': 0.0,  # 预测的改善程度（如果delta < 0，表示改善）
        }
        
        # 提取Granger检验特征
        # ⭐ 改进：即使不显著，也提取p值信息（p值本身有信息量）
        if granger_summary.get('ok'):
            causal_features['has_granger_causality'] = True
            causal_features['granger_lag'] = granger_summary.get('best_lag')
            causal_features['granger_pvalue'] = granger_summary.get('best_pvalue')
            if causal_features['granger_pvalue'] is not None:
                causal_features['granger_strength'] = 1.0 - causal_features['granger_pvalue']
        else:
            # ⭐ 改进：即使不显著，也提取p值（用于特征工程）
            # p值接近阈值（如0.1-0.3）可能仍有弱信号
            best_pvalue = granger_summary.get('best_pvalue')
            if best_pvalue is not None:
                causal_features['granger_pvalue'] = best_pvalue
                # 即使不显著，p值越小，仍可能有弱因果关系
                # 使用平滑函数：strength = max(0, 1 - pvalue / threshold)
                threshold = 0.1  # 当前阈值
                causal_features['granger_strength'] = max(0.0, 1.0 - best_pvalue / threshold) * 0.5  # 降低权重
                causal_features['granger_lag'] = granger_summary.get('best_lag')
        
        # 提取SCM反事实特征
        if scm_summary.get('ok'):
            cf = scm_summary.get('counterfactual', {})
            if cf.get('ok'):
                delta = cf.get('delta', 0)
                causal_features['scm_intervention_effect'] = delta
                causal_features['scm_feature_importance'] = abs(delta)
                # 如果delta < 0，表示干预后评级改善（即当前风险较高）
                if delta < 0:
                    causal_features['scm_predicted_improvement'] = abs(delta)
        
        return causal_features


def _demo_run() -> None:
    """
    仅用于快速联调：读取模块1/2输出结构并运行模块3。
    """
    import os
    import sys

    # 添加项目根目录到路径
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, project_root)
    sys.path.insert(0, os.path.join(project_root, "module1"))
    sys.path.insert(0, os.path.join(project_root, "module2"))

    from module1.data_preprocessing import DataPreprocessor
    from module1.module1_agent_detection_new import MultiAgentDetector
    from module2.module2_semantic_consistency import LLMSemanticConsistencyModule

    # 使用相对路径（自动计算）
    pre = DataPreprocessor(data_path=None)
    print(f"数据路径: {pre.data_path}")
    
    # 加载3个季度的数据（t-2, t-1, t）
    temporal = pre.prepare_temporal_data(start_year=2022, start_quarter=1, num_quarters=3)

    # 提取评级数据
    ratings_list = temporal.get('ratings', [])
    if ratings_list is not None and len(ratings_list) >= 3:
        ratings_t_minus_2 = ratings_list[0]
        ratings_t_minus_1 = ratings_list[1]
        ratings_t = ratings_list[2]
    else:
        ratings_t_minus_2 = None
        ratings_t_minus_1 = None
        ratings_t = ratings_list[0] if ratings_list and len(ratings_list) > 0 else None

    # 运行模块一
    m1 = MultiAgentDetector(
        degree_change_threshold=1.0,
        neighbor_overlap_threshold=0.25,
        min_degree=3,
        min_confidence=0.6,
        correlation_deviation_sigma=2.0,
        rating_jump_threshold=2,
        financial_improvement_threshold=0.10,
        top_k=None,
        top_percent=0.10,
        agent2_history_file="agent2_history.pkl",
        verbose=True
    )
    m1_out = m1.detect_anomalies(
        node_features_t_minus_2=temporal["node_features"][0],
        node_features_t_minus_1=temporal["node_features"][1],
        node_features_t=temporal["node_features"][2],
        adj_t_minus_2=temporal["adjacency_matrices"][0],
        adj_t_minus_1=temporal["adjacency_matrices"][1],
        adj_t=temporal["adjacency_matrices"][2],
        node_ids=temporal["node_ids"],
        feature_group_indices=pre.feature_group_indices,
        ratings_t_minus_2=ratings_t_minus_2,
        ratings_t_minus_1=ratings_t_minus_1,
        ratings_t=ratings_t,
        compute_rewards=True
    )

    # 运行模块二
    m2 = LLMSemanticConsistencyModule(feature_group_indices=pre.feature_group_indices, device="cpu")
    m2_out = m2.refine_anomalies(
        module1_results=m1_out,
        node_features=temporal["node_features"][2],
        adj_matrix=temporal["adjacency_matrices"][2],
        node_ids=temporal["node_ids"],
        ratings=ratings_t,
    )

    # 准备多季度评级序列（真正的时序数据）
    # 方法：分别加载每个季度的数据以获取真实的评级序列
    ratings_seq = []
    node_ids_check = temporal["node_ids"]  # 用于验证节点ID一致性
    start_year = 2022
    start_quarter = 1
    
    for quarter_offset in range(3):  # 0=t-2, 1=t-1, 2=t
        # 计算目标季度
        target_quarter = start_quarter - (2 - quarter_offset)
        target_year = start_year
        
        # 处理跨年情况
        while target_quarter < 1:
            target_quarter += 4
            target_year -= 1
        while target_quarter > 4:
            target_quarter -= 4
            target_year += 1
        
        try:
            # 加载单个季度数据获取评级
            quarter_node_df, _ = pre.load_single_quarter_data(target_year, target_quarter)
            
            # 检查节点ID是否一致（使用index列）
            quarter_node_ids = quarter_node_df['index'].astype(int).tolist()
            
            # 如果节点ID一致，提取评级；否则需要对齐
            if 'rank_next_quarter' in quarter_node_df.columns:
                if set(quarter_node_ids) == set(node_ids_check):
                    # 节点ID一致，直接提取
                    quarter_ratings = quarter_node_df['rank_next_quarter'].values
                    # 按照node_ids_check的顺序重新排序
                    node_id_to_rating = dict(zip(quarter_node_ids, quarter_ratings))
                    ordered_ratings = np.array([node_id_to_rating.get(nid, np.nan) for nid in node_ids_check])
                    ratings_seq.append(ordered_ratings)
                else:
                    # 节点ID不完全一致，需要对齐（使用交集）
                    common_ids = list(set(quarter_node_ids) & set(node_ids_check))
                    if len(common_ids) > 0:
                        node_id_to_rating = dict(zip(quarter_node_ids, quarter_node_df['rank_next_quarter'].values))
                        ordered_ratings = np.array([node_id_to_rating.get(nid, np.nan) for nid in node_ids_check])
                        ratings_seq.append(ordered_ratings)
                    else:
                        print(f"Warning: 季度 {target_year}Q{target_quarter} 无共同节点，使用当前季度数据")
                        ratings_seq.append(ratings_t if ratings_t is not None else np.full(len(node_ids_check), np.nan))
            else:
                print(f"Warning: 季度 {target_year}Q{target_quarter} 无评级数据，使用当前季度数据")
                ratings_seq.append(ratings_t if ratings_t is not None else np.full(len(node_ids_check), np.nan))
        except Exception as e:
            print(f"Warning: 加载季度 {target_year}Q{target_quarter} 数据失败: {e}，使用当前季度数据")
            ratings_seq.append(ratings_t if ratings_t is not None else np.full(len(node_ids_check), np.nan))
    
    # 确保ratings_seq长度正确且无None
    if len(ratings_seq) != 3:
        print("Warning: 评级序列长度不正确，使用当前季度数据填充")
        current_ratings = ratings_t if ratings_t is not None else np.full(len(node_ids_check), np.nan)
        while len(ratings_seq) < 3:
            ratings_seq.append(current_ratings.copy())
    
    # 转换为numpy数组列表
    ratings_seq = [np.array(r) if r is not None else np.full(len(node_ids_check), np.nan) for r in ratings_seq]
    
    # 初始化模块三分析器
    analyzer = Module3SpatioTemporalRiskAnalyzer(
        device="cpu",
        dgarp_steps=5,
        dgarp_alpha=0.7,
        topk=20,
        granger_max_lag=3,
        granger_p=0.05,
        stgcn_hidden=64
    )
    
    # 执行模块三分析
    # 注意：causal_feature_idx需要根据实际特征列确定，这里假设Tier_1_Ratio的索引为26
    # 如果特征顺序不同，需要调整此参数
    out = analyzer.run(
        module2_results=m2_out,
        node_ids=temporal["node_ids"],
        adj_t=temporal["adjacency_matrices"][2],
        node_features_seq=temporal["node_features"],
        ratings_seq=ratings_seq,
        causal_feature_idx=26  # 需要根据实际特征列调整
    )

    # 输出结果
    print("\n" + "="*60)
    print("模块三：时空图传播一致性分析结果")
    print("="*60)
    print(f"\n高风险传播源节点 (Top {len(out.high_risk_source_nodes)}):")
    for i, (node_id, score) in enumerate(zip(out.high_risk_source_nodes, out.risk_scores), 1):
        print(f"  {i}. 节点 {node_id}: 风险分数 {score:.4f}")
    
    print(f"\n风险分数统计:")
    print(f"  平均分数: {np.mean(out.risk_scores):.4f}")
    print(f"  最高分数: {np.max(out.risk_scores):.4f}")
    print(f"  最低分数: {np.min(out.risk_scores):.4f}")
    
    print(f"\nGranger因果检验结果:")
    if out.granger_summary.get('ok'):
        print(f"  ✓ 检测到显著因果关系")
        print(f"  最显著滞后: {out.granger_summary.get('best_lag')} 季度")
        print(f"  p值: {out.granger_summary.get('best_pvalue', 0):.4f}")
    else:
        print(f"  ✗ 未检测到显著因果关系")
        print(f"  原因: {out.granger_summary.get('note', '未知')}")
    
    print(f"\nSCM反事实推断结果:")
    if out.scm_summary.get('ok'):
        cf = out.scm_summary.get('counterfactual', {})
        if cf.get('ok'):
            print(f"  ✓ 成功执行反事实推断")
            print(f"  事实预测值: {cf.get('factual_pred', 0):.4f}")
            print(f"  反事实预测值: {cf.get('counterfactual_pred', 0):.4f}")
            print(f"  变化量 (delta): {cf.get('delta', 0):.4f}")
        else:
            print(f"  ✗ 反事实推断失败: {cf.get('note', '未知')}")
    else:
        print(f"  ✗ SCM分析失败: {out.scm_summary.get('note', '未知')}")
    
    if out.stgcn_scores:
        print(f"\nSTGCN连锁下滑模式评分:")
        print(f"  平均分数: {np.mean(out.stgcn_scores):.4f}")
        print(f"  最高分数: {np.max(out.stgcn_scores):.4f}")
        high_stgcn_count = sum(1 for s in out.stgcn_scores if s > np.percentile(out.stgcn_scores, 85))
        print(f"  高分节点数 (>85%分位数): {high_stgcn_count}")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    _demo_run()

