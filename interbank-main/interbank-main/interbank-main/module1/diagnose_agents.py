"""
诊断脚本：检查Agent2和Agent3为什么不工作
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from data_preprocessing import DataPreprocessor
from module1_agent_detection_new import MultiAgentDetector
# 或者使用优化版本：
# from module1_agent_detection_optimized import MultiAgentDetector

print("=" * 60)
print("Agent诊断脚本")
print("=" * 60)

# 加载数据
preprocessor = DataPreprocessor(data_path="../datasets")
temporal_data = preprocessor.prepare_temporal_data(
    start_year=2016,
    start_quarter=3,
    num_quarters=3
)

print(f"\n1. 数据加载情况:")
print(f"   节点数: {len(temporal_data['node_ids'])}")
print(f"   特征维度: {temporal_data['node_features'][0].shape[1]}")
print(f"   评级数据是否存在: {temporal_data.get('ratings') is not None}")
if temporal_data.get('ratings') is not None:
    print(f"   评级数据范围: [{temporal_data['ratings'].min()}, {temporal_data['ratings'].max()}]")
    print(f"   评级数据缺失数: {np.isnan(temporal_data['ratings']).sum()}")

# 运行检测
detector = MultiAgentDetector(
    top_percent=0.05
)

results = detector.detect_anomalies(
    node_features_t_minus_2=temporal_data['node_features'][0],
    node_features_t_minus_1=temporal_data['node_features'][1],
    node_features_t=temporal_data['node_features'][2],
    adj_t_minus_2=temporal_data['adjacency_matrices'][0],
    adj_t_minus_1=temporal_data['adjacency_matrices'][1],
    adj_t=temporal_data['adjacency_matrices'][2],
    node_ids=temporal_data['node_ids'],
    feature_group_indices=preprocessor.feature_group_indices,
    ratings_t_minus_2=None,  # 模拟缺失情况
    ratings_t_minus_1=None,
    ratings_t=temporal_data.get('ratings')
)

print(f"\n2. 各Agent检测结果:")
print(f"   Agent1检测到: {len(results['agent_results']['agent1']['anomaly_nodes'])} 个异常")
print(f"   Agent2检测到: {len(results['agent_results']['agent2']['anomaly_nodes'])} 个异常")
print(f"   Agent3检测到: {len(results['agent_results']['agent3']['anomaly_nodes'])} 个异常")

# 诊断Agent2
print(f"\n3. Agent2诊断:")
agent2_result = results['agent_results']['agent2']
agent2_details = agent2_result.get('details', {})
group_correlations = agent2_details.get('group_correlations', {})
deviations = agent2_details.get('deviations', {})

print(f"   特征组数量: {len(preprocessor.feature_group_indices)}")
print(f"   检测到相关系数的组数: {len(group_correlations)}")
print(f"   计算偏差的组数: {len(deviations)}")

if len(deviations) > 0:
    print(f"   各组的偏差值:")
    for group, dev in deviations.items():
        print(f"     {group}: {dev:.4f} (阈值: 2.0)")
else:
    print(f"   警告: 没有计算偏差，可能原因:")
    print(f"     - 历史数据不足（需要至少3个历史值）")
    print(f"     - 特征组映射失败")

# 检查历史数据积累
print(f"\n4. Agent2历史数据检查:")
# 检查特征组映射
for group_name, indices in preprocessor.feature_group_indices.items():
    print(f"   {group_name}: {len(indices)} 个特征")

# 诊断Agent3
print(f"\n5. Agent3诊断:")
if temporal_data.get('ratings') is None:
    print(f"   评级数据缺失 → Agent3无法工作")
else:
    ratings = temporal_data.get('ratings')
    print(f"   评级数据统计:")
    print(f"     总节点数: {len(ratings)}")
    print(f"     缺失值数: {np.isnan(ratings).sum()}")
    print(f"     评级范围: [{np.nanmin(ratings)}, {np.nanmax(ratings)}]")
    print(f"     评级分布: {pd.Series(ratings).value_counts().to_dict()}")
    
    # 检查是否有评级跳跃
    if len(results['agent_results']['agent3']['anomaly_nodes']) == 0:
        print(f"   未检测到异常，可能原因:")
        print(f"     - 评级数据只有1个季度（需要3个季度）")
        print(f"     - 评级跳跃不足（阈值=2）")
        print(f"     - 财务指标改善幅度足够")

print(f"\n6. 融合后结果:")
print(f"   最终异常节点数: {len(results['anomaly_nodes'])}")
if len(results['anomaly_nodes']) > 0:
    type_counts = pd.Series(results['anomaly_types']).value_counts()
    print(f"   异常类型分布:")
    for atype, count in type_counts.items():
        print(f"     {atype}: {count}")
