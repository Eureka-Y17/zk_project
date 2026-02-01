"""
连续运行多个季度，让Agent2积累历史数据

使用方法：
1. 首次运行：Agent2只积累数据，不检测异常
2. 第二次运行：Agent2开始检测异常（如果有历史数据）
3. 第三次及以后：Agent2正常检测异常
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from data_preprocessing import DataPreprocessor
from module1_agent_detection_new import MultiAgentDetector

print("=" * 80)
print("多季度连续运行 - 让Agent2积累历史数据")
print("=" * 80)

# 配置
DATA_PATH = "../datasets"
AGENT2_HISTORY_FILE = "agent2_history.pkl"

# 初始化预处理器
preprocessor = DataPreprocessor(data_path=DATA_PATH)

# 定义要运行的季度范围
start_year = 2016
start_quarter = 1
# 计算可用的季度数：2016Q1 到 2023Q4 = (2023-2016)*4 + (4-1) + 1 = 32个季度
end_year = 2023
end_quarter = 4
num_quarters_to_run = (end_year - start_year) * 4 + (end_quarter - start_quarter) + 1  # 运行所有可用季度（2016Q1到2023Q4）

print(f"\n运行计划：从 {start_year}年Q{start_quarter} 开始，运行 {num_quarters_to_run} 个季度")
print(f"Agent2历史数据将保存在: {AGENT2_HISTORY_FILE}\n")

# 检查是否存在历史数据文件
if os.path.exists(AGENT2_HISTORY_FILE):
    print(f"✅ 发现已有历史数据文件: {AGENT2_HISTORY_FILE}")
    print(f"   继续积累数据...\n")
else:
    print(f"📝 首次运行，将创建新的历史数据文件: {AGENT2_HISTORY_FILE}\n")

results_summary = []

for quarter_offset in range(num_quarters_to_run):
    current_quarter = start_quarter + quarter_offset
    current_year = start_year + (current_quarter - 1) // 4
    current_quarter_adj = ((current_quarter - 1) % 4) + 1
    
    print(f"{'='*80}")
    print(f"季度 {quarter_offset + 1}/{num_quarters_to_run}: {current_year}年Q{current_quarter_adj}")
    print(f"{'='*80}")
    
    # 检查是否有足够的历史数据（需要3个季度：t-2, t-1, t）
    if current_quarter_adj < 3:
        print(f"⚠️ 需要至少3个季度的数据，当前季度不足，跳过检测（只积累数据）")
        
        # 只加载当前季度数据，让Agent2积累历史数据
        try:
            node_df, _ = preprocessor.load_single_quarter_data(current_year, current_quarter_adj)
            
            # 手动触发Agent2的数据积累（创建一个临时检测器）
            detector = MultiAgentDetector(
                agent2_history_file=AGENT2_HISTORY_FILE,
                verbose=False
            )
            
            # 准备数据（只需要当前季度）
            temporal_data = preprocessor.prepare_temporal_data(
                start_year=current_year,
                start_quarter=current_quarter_adj,
                num_quarters=1  # 只加载1个季度
            )
            
            # 只调用Agent2来积累数据
            _ = detector.agent2.detect(
                feature_matrix_t=temporal_data['node_features'][0],
                feature_group_indices=preprocessor.feature_group_indices,
                node_ids=temporal_data['node_ids']
            )
            
            print(f"✅ 数据已积累（季度 {current_year}Q{current_quarter_adj}）")
        except Exception as e:
            print(f"❌ 数据积累失败: {e}")
        
        continue
    
    try:
        # 准备时序数据（t-2, t-1, t）
        print("加载数据...")
        temporal_data = preprocessor.prepare_temporal_data(
            start_year=current_year,
            start_quarter=current_quarter_adj,
            num_quarters=3
        )
        
        # 获取所有季度的评级数据（修复：需要从各个季度加载）
        ratings_list = []
        for i in range(3):
            # 计算对应季度
            target_quarter = current_quarter_adj - (2 - i)
            target_year = current_year
            while target_quarter < 1:
                target_quarter += 4
                target_year -= 1
            
            node_df_temp, _ = preprocessor.load_single_quarter_data(target_year, target_quarter)
            if 'rank_next_quarter' in node_df_temp.columns:
                ratings_list.append(node_df_temp['rank_next_quarter'].values)
            else:
                ratings_list.append(None)
        
        ratings_t_minus_2 = ratings_list[0] if len(ratings_list) > 0 else None
        ratings_t_minus_1 = ratings_list[1] if len(ratings_list) > 1 else None
        ratings_t = ratings_list[2] if len(ratings_list) > 2 else None
        
        print(f"节点数: {len(temporal_data['node_ids'])}")
        print(f"评级数据: Q-2={ratings_t_minus_2 is not None}, Q-1={ratings_t_minus_1 is not None}, Q={ratings_t is not None}")
        
        # 初始化检测器（使用历史数据文件，参数与module1_agent_detection_new.py保持一致）
        detector = MultiAgentDetector(
            # Agent1 参数（与module1_agent_detection_new.py一致）
            degree_change_threshold=1.0,        # 从0.5提高到1.0（翻倍才认为是异常，更严格）
            neighbor_overlap_threshold=0.25,    # 从0.3降低到0.25（更严格的邻居变化要求）
            min_degree=3,                        # 从2提高到3（过滤更多小度数节点，减少噪声）
            min_confidence=0.6,                  # 从0.3提高到0.6（更高置信度要求，减少误报）
            
            # Agent2 / Agent3 参数（与module1_agent_detection_new.py一致）
            correlation_deviation_sigma=2.0,
            rating_jump_threshold=2,
            financial_improvement_threshold=0.10,  # 从0.05提高到0.10
            
            # 融合与输出控制
            top_percent=0.05,
            agent2_history_file=AGENT2_HISTORY_FILE,  # 使用持久化的历史数据
            verbose=True
        )
        
        # 执行检测
        print("\n开始检测...")
        results = detector.detect_anomalies(
            node_features_t_minus_2=temporal_data['node_features'][0],
            node_features_t_minus_1=temporal_data['node_features'][1],
            node_features_t=temporal_data['node_features'][2],
            adj_t_minus_2=temporal_data['adjacency_matrices'][0],
            adj_t_minus_1=temporal_data['adjacency_matrices'][1],
            adj_t=temporal_data['adjacency_matrices'][2],
            node_ids=temporal_data['node_ids'],
            feature_group_indices=preprocessor.feature_group_indices,
            ratings_t_minus_2=ratings_t_minus_2,
            ratings_t_minus_1=ratings_t_minus_1,
            ratings_t=ratings_t
        )
        
        # 保存结果
        summary = {
            'quarter': f"{current_year}Q{current_quarter_adj}",
            'agent1_count': len(results['agent_results']['agent1']['anomaly_nodes']),
            'agent2_count': len(results['agent_results']['agent2']['anomaly_nodes']),
            'agent3_count': len(results['agent_results']['agent3']['anomaly_nodes']),
            'final_count': len(results['anomaly_nodes'])
        }
        results_summary.append(summary)
        
        # 检查Agent2的历史数据积累情况
        agent2_stats = results['agent_results']['agent2'].get('details', {}).get('stats_info', {})
        insufficient_groups = agent2_stats.get('groups_with_insufficient_history', [])
        if len(insufficient_groups) > 0:
            print(f"\n📊 Agent2历史数据状态:")
            print(f"   仍有 {len(insufficient_groups)} 个特征组历史数据不足")
        else:
            print(f"\n✅ Agent2历史数据已充足，所有特征组都可以正常检测")
        
        # 保存异常结果
        if results['anomaly_nodes']:
            output_file = f"module1_anomalies_{current_year}Q{current_quarter_adj}.csv"
            df_out = pd.DataFrame({
                "node_id": [temporal_data['node_ids'][i] for i in results['anomaly_nodes']],
                "node_index": results['anomaly_nodes'],
                "anomaly_type": results['anomaly_types'],
                "confidence": results['confidence_scores'],
            })
            df_out.to_csv(output_file, index=False, encoding="utf-8-sig")
            print(f"✅ 结果已保存到: {output_file}")
        
        print()
        
    except Exception as e:
        print(f"❌ 处理季度 {current_year}Q{current_quarter_adj} 时出错: {e}")
        import traceback
        traceback.print_exc()
        continue

# 汇总结果
print(f"\n{'='*80}")
print("运行汇总")
print(f"{'='*80}")
print(f"\n{'季度':<12} {'Agent1':<10} {'Agent2':<10} {'Agent3':<10} {'最终':<10}")
print("-" * 60)
for summary in results_summary:
    print(f"{summary['quarter']:<12} {summary['agent1_count']:<10} {summary['agent2_count']:<10} {summary['agent3_count']:<10} {summary['final_count']:<10}")

print(f"\n✅ Agent2历史数据已保存到: {AGENT2_HISTORY_FILE}")
print(f"   下次运行时会自动加载此历史数据，Agent2可以立即开始检测异常")
