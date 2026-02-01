"""
连续测试32个季度（2016Q1-2023Q4）的Agent2检测
分析哪些季度检测到0个异常节点，以及原因
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from data_preprocessing import DataPreprocessor
from module1_agent_detection_new import Agent2_FeatureSentinel
import pickle

print("=" * 80)
print("Agent2连续测试 - 32个季度（2016Q1-2023Q4）")
print("=" * 80)

# 初始化
preprocessor = DataPreprocessor(data_path=None)
agent2 = Agent2_FeatureSentinel(
    correlation_deviation_sigma=2.0,
    history_file="agent2_history_test.pkl",  # 使用单独的测试历史文件
    min_historical_samples=2
)

# 测试32个季度
start_year = 2016
end_year = 2023
results = []

print(f"\n开始测试...")
print("-" * 80)

for year in range(start_year, end_year + 1):
    for quarter in range(1, 5):
        quarter_key = f"{year}Q{quarter}"
        try:
            # 加载数据
            node_df, edge_df = preprocessor.load_single_quarter_data(year, quarter)
            node_df_clean, edge_df_clean = preprocessor.clean_data(node_df, edge_df)
            node_df_norm = preprocessor.normalize_features(node_df_clean, fit=True)
            
            # 提取特征矩阵
            feature_columns = [col for col in node_df_norm.columns 
                            if col not in ['index', 'rank_next_quarter', 'srisk_ratio', 'srisk_value']]
            feature_matrix = node_df_norm[feature_columns].values
            
            # 获取节点ID
            node_ids = node_df_norm['index'].astype(int).tolist() if 'index' in node_df_norm.columns else list(range(len(node_df_norm)))
            
            # 获取特征组索引
            feature_group_indices = {}
            for group_name, feature_names in preprocessor.FEATURE_GROUPS.items():
                indices = []
                for name in feature_names:
                    if name in feature_columns:
                        indices.append(feature_columns.index(name))
                if len(indices) >= 2:  # 至少2个特征才能计算相关性
                    feature_group_indices[group_name] = indices
            
            # Agent2检测
            result = agent2.detect(
                feature_matrix_t=feature_matrix,
                feature_group_indices=feature_group_indices,
                node_ids=node_ids
            )
            
            anomaly_count = len(result.get('anomaly_nodes', []))
            details = result.get('details', {})
            stats_info = details.get('stats_info', {})
            deviations = details.get('deviations', {})
            group_correlations = details.get('group_correlations', {})
            
            # 分析原因
            reasons = []
            
            # 原因1：历史数据不足
            insufficient_history = stats_info.get('groups_with_insufficient_history', [])
            if len(insufficient_history) > 0:
                reasons.append(f"历史数据不足: {len(insufficient_history)}个特征组")
            
            # 原因2：没有特征组偏离
            groups_tested = stats_info.get('groups_tested', [])
            groups_with_deviation = [g for g in groups_tested if g in deviations]
            if len(groups_with_deviation) == 0:
                reasons.append("没有特征组偏离超过阈值")
            else:
                # 原因3：偏离但未检测到节点
                groups_with_high_deviation = [g for g, d in deviations.items() if d > agent2.correlation_deviation_sigma]
                if len(groups_with_high_deviation) > 0 and anomaly_count == 0:
                    reasons.append(f"有{len(groups_with_high_deviation)}个特征组偏离，但距离阈值太严格")
            
            # 原因4：所有特征组历史数据为零标准差
            zero_deviation = stats_info.get('groups_with_zero_deviation', [])
            if len(zero_deviation) > 0:
                reasons.append(f"历史数据零标准差: {len(zero_deviation)}个特征组")
            
            # 记录结果
            result_info = {
                'quarter': quarter_key,
                'year': year,
                'quarter_num': quarter,
                'anomaly_count': anomaly_count,
                'groups_tested': len(groups_tested),
                'groups_with_deviation': len(groups_with_deviation),
                'groups_with_high_deviation': len([g for g, d in deviations.items() if d > agent2.correlation_deviation_sigma]) if deviations else 0,
                'insufficient_history_count': len(insufficient_history),
                'zero_deviation_count': len(zero_deviation),
                'reasons': reasons,
                'deviations': deviations.copy(),
                'group_correlations': group_correlations.copy()
            }
            results.append(result_info)
            
            # 输出当前结果
            status = "[有异常]" if anomaly_count > 0 else "[0异常]"
            print(f"{quarter_key}: {status} 检测到 {anomaly_count} 个异常节点", end="")
            if reasons:
                print(f" | 原因: {', '.join(reasons)}")
            else:
                print()
            
        except FileNotFoundError:
            results.append({
                'quarter': quarter_key,
                'year': year,
                'quarter_num': quarter,
                'anomaly_count': -1,  # -1表示文件不存在
                'reasons': ['文件不存在']
            })
            print(f"{quarter_key}: [文件不存在]")
        except Exception as e:
            results.append({
                'quarter': quarter_key,
                'year': year,
                'quarter_num': quarter,
                'anomaly_count': -2,  # -2表示加载失败
                'reasons': [f'加载失败: {str(e)[:50]}']
            })
            print(f"{quarter_key}: [加载失败] {str(e)[:50]}")

# 统计汇总
print(f"\n\n统计汇总：")
print("=" * 80)

quarters_with_anomalies = [r for r in results if r['anomaly_count'] > 0]
quarters_with_zero = [r for r in results if r['anomaly_count'] == 0]
quarters_failed = [r for r in results if r['anomaly_count'] < 0]

print(f"\n1. 总体统计：")
print(f"  总季度数: {len(results)}")
print(f"  检测到异常的季度: {len(quarters_with_anomalies)} 个")
print(f"  检测到0异常的季度: {len(quarters_with_zero)} 个")
print(f"  加载失败的季度: {len(quarters_failed)} 个")

if len(quarters_with_zero) > 0:
    print(f"\n2. 检测到0异常的季度列表：")
    for r in quarters_with_zero:
        print(f"  {r['quarter']}: {', '.join(r.get('reasons', ['未知原因']))}")
        if r.get('groups_with_high_deviation', 0) > 0:
            print(f"    - 有{r['groups_with_high_deviation']}个特征组偏离超过阈值，但未检测到节点")

# 按年份统计
print(f"\n3. 按年份统计：")
for year in range(start_year, end_year + 1):
    year_results = [r for r in results if r['year'] == year]
    year_with_anomalies = [r for r in year_results if r['anomaly_count'] > 0]
    year_with_zero = [r for r in year_results if r['anomaly_count'] == 0]
    
    print(f"  {year}年: 有异常 {len(year_with_anomalies)}/4, 0异常 {len(year_with_zero)}/4")
    if len(year_with_zero) > 0:
        zero_quarters = [r['quarter'] for r in year_with_zero]
        print(f"    0异常季度: {', '.join(zero_quarters)}")

# 分析主要原因
print(f"\n4. 主要原因分析：")
all_reasons = {}
for r in quarters_with_zero:
    for reason in r.get('reasons', []):
        reason_key = reason.split(':')[0] if ':' in reason else reason
        all_reasons[reason_key] = all_reasons.get(reason_key, 0) + 1

for reason, count in sorted(all_reasons.items(), key=lambda x: x[1], reverse=True):
    print(f"  {reason}: {count} 个季度")

# 历史数据积累情况
print(f"\n5. 历史数据积累情况：")
insufficient_by_quarter = {}
for r in results:
    if r['anomaly_count'] >= 0:  # 排除加载失败的
        q = r['quarter']
        insufficient_by_quarter[q] = r.get('insufficient_history_count', 0)

print(f"  前10个季度历史数据不足情况：")
for i, (q, count) in enumerate(list(insufficient_by_quarter.items())[:10]):
    print(f"    {q}: {count} 个特征组历史数据不足")

# 保存详细结果到CSV
output_file = "agent2_test_results.csv"
df_results = pd.DataFrame(results)
df_results.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"\n6. 详细结果已保存到: {output_file}")

print("\n" + "=" * 80)
print("测试完成")
print("=" * 80)
