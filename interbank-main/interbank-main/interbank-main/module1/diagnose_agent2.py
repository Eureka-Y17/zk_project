"""
诊断Agent2为什么总是检测到0个异常节点

运行此脚本可以查看Agent2的详细检测过程
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from data_preprocessing import DataPreprocessor
from module1_agent_detection_new import Agent2_FeatureSentinel

print("=" * 80)
print("Agent2 诊断工具")
print("=" * 80)

# 初始化
preprocessor = DataPreprocessor(data_path=None)
temporal_data = preprocessor.prepare_temporal_data(
    start_year=2016,
    start_quarter=3,
    num_quarters=3
)

# 初始化Agent2（使用历史数据）
agent2 = Agent2_FeatureSentinel(
    correlation_deviation_sigma=2.0,
    history_file="agent2_history.pkl"
)

# 执行检测
result = agent2.detect(
    feature_matrix_t=temporal_data['node_features'][2],
    feature_group_indices=preprocessor.feature_group_indices,
    node_ids=temporal_data['node_ids']
)

print(f"\n检测结果: {len(result['anomaly_nodes'])} 个异常节点")
print(f"异常类型: {pd.Series(result['anomaly_types']).value_counts().to_dict()}")

# 详细分析
details = result.get('details', {})
deviations = details.get('deviations', {})
group_correlations = details.get('group_correlations', {})
stats_info = details.get('stats_info', {})

print(f"\n{'='*80}")
print("详细诊断信息")
print(f"{'='*80}")

print(f"\n1. 特征组测试情况:")
print(f"   - 测试的特征组数: {len(stats_info.get('groups_tested', []))}")
print(f"   - 历史数据不足的组数: {len(stats_info.get('groups_with_insufficient_history', []))}")
print(f"   - 标准差为0的组数: {len(stats_info.get('groups_with_zero_deviation', []))}")

print(f"\n2. 偏离检测情况:")
print(f"   - 偏离超过阈值的特征组数: {len(deviations)}")
if deviations:
    print(f"\n   偏离详情:")
    for group_name, dev in sorted(deviations.items(), key=lambda x: x[1], reverse=True):
        corr = group_correlations.get(group_name, 0)
        print(f"   - {group_name:20s}: 偏离={dev:6.2f}σ, 当前相关系数={corr:.4f}")

print(f"\n3. 节点级检测分析:")
if len(deviations) > 0 and len(result['anomaly_nodes']) == 0:
    print(f"   ⚠️  问题: 有 {len(deviations)} 个特征组偏离，但未检测到异常节点")
    print(f"   可能原因:")
    print(f"   a) 距离阈值(95%分位数)太严格")
    print(f"   b) 节点特征分布较均匀，没有明显的离群点")
    print(f"   c) 需要调整检测逻辑（例如降低距离阈值或改变检测策略）")
    
    # 手动检查一个偏离的特征组
    if deviations:
        test_group = list(deviations.keys())[0]
        feature_indices = preprocessor.feature_group_indices.get(test_group, [])
        if feature_indices:
            print(f"\n   手动检查特征组 '{test_group}':")
            group_features = temporal_data['node_features'][2][:, feature_indices]
            
            # 计算所有节点之间的距离
            distances_all = []
            for node_idx in range(min(100, group_features.shape[0])):  # 只检查前100个节点
                node_features = group_features[node_idx]
                other_nodes_features = np.delete(group_features, node_idx, axis=0)
                distances = np.sqrt(np.sum((node_features - other_nodes_features) ** 2, axis=1))
                avg_distance = np.mean(distances)
                distances_all.append(avg_distance)
            
            if distances_all:
                distances_all = np.array(distances_all)
                distance_threshold = np.percentile(distances_all, 95)
                print(f"   - 节点平均距离: 最小={distances_all.min():.4f}, "
                      f"最大={distances_all.max():.4f}, "
                      f"平均={distances_all.mean():.4f}")
                print(f"   - 95%分位数阈值: {distance_threshold:.4f}")
                print(f"   - 超过阈值的节点数: {np.sum(distances_all > distance_threshold)}")
                print(f"   - 如果阈值降低到90%分位数: {np.percentile(distances_all, 90):.4f}, "
                      f"超过的节点数: {np.sum(distances_all > np.percentile(distances_all, 90))}")
else:
    print(f"   ✅ 正常: 检测到 {len(result['anomaly_nodes'])} 个异常节点")

print(f"\n{'='*80}")
