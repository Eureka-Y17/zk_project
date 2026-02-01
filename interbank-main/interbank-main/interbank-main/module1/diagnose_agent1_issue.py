"""
诊断Agent1为什么检测到4084个异常节点（几乎全部节点）
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from data_preprocessing import DataPreprocessor

print("=" * 60)
print("Agent1问题诊断")
print("=" * 60)

# 加载数据
preprocessor = DataPreprocessor(data_path="../datasets")
temporal_data = preprocessor.prepare_temporal_data(
    start_year=2016,
    start_quarter=3,
    num_quarters=3
)

adj_t_minus_1 = temporal_data['adjacency_matrices'][1]
adj_t = temporal_data['adjacency_matrices'][2]

print(f"\n1. 邻接矩阵基本信息:")
print(f"   adj_t_minus_1形状: {adj_t_minus_1.shape}")
print(f"   adj_t形状: {adj_t.shape}")
print(f"   节点数: {len(temporal_data['node_ids'])}")

print(f"\n2. 邻接矩阵统计:")
print(f"   adj_t_minus_1非零元素: {np.sum(adj_t_minus_1 > 0)}")
print(f"   adj_t非零元素: {np.sum(adj_t > 0)}")
print(f"   adj_t_minus_1非零比例: {np.sum(adj_t_minus_1 > 0) / (adj_t_minus_1.shape[0] * adj_t_minus_1.shape[1]):.4f}")
print(f"   adj_t非零比例: {np.sum(adj_t > 0) / (adj_t.shape[0] * adj_t.shape[1]):.4f}")

# 计算度数
degrees_t_minus_1 = np.sum(adj_t_minus_1 > 0, axis=1)
degrees_t = np.sum(adj_t > 0, axis=1)

print(f"\n3. 节点度数统计:")
print(f"   t-1季度度数统计:")
print(f"     最小: {degrees_t_minus_1.min()}, 最大: {degrees_t_minus_1.max()}, 平均: {degrees_t_minus_1.mean():.2f}")
print(f"     度数为0的节点: {np.sum(degrees_t_minus_1 == 0)} 个")
print(f"   t季度度数统计:")
print(f"     最小: {degrees_t.min()}, 最大: {degrees_t.max()}, 平均: {degrees_t.mean():.2f}")
print(f"     度数为0的节点: {np.sum(degrees_t == 0)} 个")

# 计算度数变化
degree_changes = []
for i in range(len(degrees_t_minus_1)):
    if degrees_t_minus_1[i] > 0:
        change_rate = abs(degrees_t[i] - degrees_t_minus_1[i]) / degrees_t_minus_1[i]
    else:
        change_rate = 1.0 if degrees_t[i] > 0 else 0.0
    degree_changes.append(change_rate)

degree_changes = np.array(degree_changes)

print(f"\n4. 度数变化率统计:")
print(f"   最小: {degree_changes.min():.4f}, 最大: {degree_changes.max():.4f}, 平均: {degree_changes.mean():.4f}")
print(f"   变化率 > 0.5的节点: {np.sum(degree_changes > 0.5)} 个 ({np.sum(degree_changes > 0.5)/len(degree_changes)*100:.1f}%)")
print(f"   变化率 > 1.0的节点: {np.sum(degree_changes > 1.0)} 个 ({np.sum(degree_changes > 1.0)/len(degree_changes)*100:.1f}%)")
print(f"   变化率 > 2.0的节点: {np.sum(degree_changes > 2.0)} 个 ({np.sum(degree_changes > 2.0)/len(degree_changes)*100:.1f}%)")

# 计算Jaccard相似度
neighbor_overlaps = []
for i in range(adj_t.shape[0]):
    neighbors_t_minus_1 = set(np.where(adj_t_minus_1[i] > 0)[0])
    neighbors_t = set(np.where(adj_t[i] > 0)[0])
    intersection = len(neighbors_t_minus_1 & neighbors_t)
    union = len(neighbors_t_minus_1 | neighbors_t)
    jaccard = intersection / union if union > 0 else 0.0
    neighbor_overlaps.append(jaccard)

neighbor_overlaps = np.array(neighbor_overlaps)

print(f"\n5. 邻居重叠度(Jaccard)统计:")
print(f"   最小: {neighbor_overlaps.min():.4f}, 最大: {neighbor_overlaps.max():.4f}, 平均: {neighbor_overlaps.mean():.4f}")
print(f"   重叠度 < 0.3的节点: {np.sum(neighbor_overlaps < 0.3)} 个 ({np.sum(neighbor_overlaps < 0.3)/len(neighbor_overlaps)*100:.1f}%)")
print(f"   重叠度 < 0.5的节点: {np.sum(neighbor_overlaps < 0.5)} 个 ({np.sum(neighbor_overlaps < 0.5)/len(neighbor_overlaps)*100:.1f}%)")
print(f"   重叠度 < 0.7的节点: {np.sum(neighbor_overlaps < 0.7)} 个 ({np.sum(neighbor_overlaps < 0.7)/len(neighbor_overlaps)*100:.1f}%)")

# 检查Agent1的检测条件
threshold_degree = 0.5
threshold_neighbor = 0.3

detected_by_degree = np.sum(degree_changes > threshold_degree)
detected_by_neighbor = np.sum((neighbor_overlaps < threshold_neighbor) & (degrees_t_minus_1 > 0))
total_detected = len(set(np.where(degree_changes > threshold_degree)[0].tolist() + 
                        np.where((neighbor_overlaps < threshold_neighbor) & (degrees_t_minus_1 > 0))[0].tolist()))

print(f"\n6. Agent1检测条件统计（阈值=degree>{threshold_degree}, neighbor<{threshold_neighbor}）:")
print(f"   因度数变化触发: {detected_by_degree} 个节点")
print(f"   因邻居变化触发: {detected_by_neighbor} 个节点")
print(f"   总异常节点数（去重后）: {total_detected} 个")
print(f"   这解释了为什么检测到约{total_detected}个异常节点！")

# 问题诊断
print(f"\n7. 问题诊断:")
if total_detected > len(degrees_t) * 0.8:
    print(f"   ⚠️ 检测到超过80%的节点为异常，可能原因：")
    print(f"      1. 邻接矩阵在不同季度之间的节点顺序不一致")
    print(f"      2. 数据预处理时节点ID映射有问题")
    print(f"      3. 网络结构在不同季度之间变化非常大（可能是数据问题）")
    print(f"      4. 阈值设置不合理（阈值过严格）")

# 检查节点ID一致性
print(f"\n8. 检查节点对齐问题:")
node_ids = temporal_data['node_ids']
print(f"   节点ID范围: [{min(node_ids)}, {max(node_ids)}]")
print(f"   节点ID唯一性: {len(node_ids) == len(set(node_ids))}")
print(f"   节点ID是否连续: {max(node_ids) - min(node_ids) + 1 == len(node_ids)}")

# 检查是否存在孤立的节点
isolated_t_minus_1 = np.sum(degrees_t_minus_1 == 0)
isolated_t = np.sum(degrees_t == 0)
print(f"\n9. 孤立节点检查:")
print(f"   t-1季度孤立节点: {isolated_t_minus_1} 个")
print(f"   t季度孤立节点: {isolated_t} 个")
print(f"   孤立节点变化: {isolated_t - isolated_t_minus_1} 个")

if isolated_t_minus_1 != isolated_t:
    print(f"   ⚠️ 孤立节点数量发生变化，说明网络结构确实在变化")

# 建议
print(f"\n10. 优化建议:")
print(f"    建议1: 检查邻接矩阵构建时的节点ID映射是否正确")
print(f"    建议2: 如果网络确实变化很大，可以调整阈值：")
print(f"       - 增大 degree_change_threshold（如从0.5到0.7或1.0）")
print(f"       - 增大 neighbor_overlap_threshold（如从0.3到0.5）")
print(f"    建议3: 使用Top-K策略（已实现），只选取最可疑的节点")
print(f"    建议4: 检查数据预处理是否正确，确保不同季度的节点ID对齐")
