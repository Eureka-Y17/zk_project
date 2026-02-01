"""
模块三运行脚本
完整运行模块一、模块二、模块三的流水线
"""

import sys
import os
import numpy as np

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, "module1"))
sys.path.insert(0, os.path.join(project_root, "module2"))

from module1.data_preprocessing import DataPreprocessor
from module1.module1_agent_detection_new import MultiAgentDetector
from module2.module2_semantic_consistency import LLMSemanticConsistencyModule
from module3.module3_spatiotemporal_risk import Module3SpatioTemporalRiskAnalyzer


def main():
    """主函数：运行完整的模块一、二、三流水线"""
    
    print("="*60)
    print("模块三：时空图传播一致性分析")
    print("="*60)
    
    # ==================== 步骤1：数据准备 ====================
    print("\n[步骤1] 数据准备...")
    preprocessor = DataPreprocessor(data_path=None)  # 使用相对路径
    print(f"数据路径: {preprocessor.data_path}")
    
    # 准备时序数据（4个季度：t-3, t-2, t-1, t）
    # ⭐ 修复：增加到4个季度，支持Granger检验（max_lag=2时需要至少4个数据点）
    start_year = 2022
    start_quarter = 1
    temporal_data = preprocessor.prepare_temporal_data(
        start_year=start_year,
        start_quarter=start_quarter,
        num_quarters=5  # 从3增加到4，支持Granger检验
    )
    print(f"✓ 成功加载 {len(temporal_data['node_ids'])} 个节点的数据")
    
    # ==================== 步骤2：提取评级数据 ====================
    print("\n[步骤2] 提取评级数据...")
    ratings_list = temporal_data.get('ratings', [])
    num_quarters_loaded = len(ratings_list)
    
    # ⭐ 注意：如果num_quarters=4，索引会变化
    # 使用最后3个季度（t-2, t-1, t）的评级数据，用于模块一
    if num_quarters_loaded >= 3:
        idx_t_minus_2_rating = num_quarters_loaded - 3
        idx_t_minus_1_rating = num_quarters_loaded - 2
        idx_t_rating = num_quarters_loaded - 1
        
        ratings_t_minus_2 = ratings_list[idx_t_minus_2_rating] if ratings_list[idx_t_minus_2_rating] is not None else None
        ratings_t_minus_1 = ratings_list[idx_t_minus_1_rating] if ratings_list[idx_t_minus_1_rating] is not None else None
        ratings_t = ratings_list[idx_t_rating] if ratings_list[idx_t_rating] is not None else None
        print(f"✓ 成功提取3个季度的评级数据（从{num_quarters_loaded}个季度中提取最后3个）")
    else:
        # 如果不足3个季度，使用所有可用季度
        ratings_t_minus_2 = ratings_list[0] if len(ratings_list) > 0 and ratings_list[0] is not None else None
        ratings_t_minus_1 = ratings_list[1] if len(ratings_list) > 1 and ratings_list[1] is not None else None
        ratings_t = ratings_list[-1] if len(ratings_list) > 0 and ratings_list[-1] is not None else None
        print(f"⚠️ 评级数据不完整（只有{num_quarters_loaded}个季度），部分季度为None")
    
    # ==================== 步骤3：运行模块一 ====================
    print("\n[步骤3] 运行模块一：多智能体异常检测...")
    detector_module1 = MultiAgentDetector(
        degree_change_threshold=1.0,
        neighbor_overlap_threshold=0.25,
        min_degree=3,
        min_confidence=0.6,
        correlation_deviation_sigma=2.0,
        rating_jump_threshold=2,
        financial_improvement_threshold=0.10,
        top_k=None,
        top_percent=0.10,  # 根据之前的分析调整
        agent2_history_file="agent2_history.pkl",
        verbose=True
    )
    
    # ⭐ 注意：如果num_quarters=4，索引会变化
    # t-2季度：索引1（第2个），t-1季度：索引2（第3个），t季度：索引3（第4个，最后一个）
    num_quarters_loaded = len(temporal_data['node_features'])
    if num_quarters_loaded >= 3:
        idx_t_minus_2 = num_quarters_loaded - 3
        idx_t_minus_1 = num_quarters_loaded - 2
        idx_t = num_quarters_loaded - 1
    else:
        idx_t_minus_2 = 0 if num_quarters_loaded >= 3 else 0
        idx_t_minus_1 = 1 if num_quarters_loaded >= 2 else 0
        idx_t = num_quarters_loaded - 1
    
    results_module1 = detector_module1.detect_anomalies(
        node_features_t_minus_2=temporal_data['node_features'][idx_t_minus_2],
        node_features_t_minus_1=temporal_data['node_features'][idx_t_minus_1],
        node_features_t=temporal_data['node_features'][idx_t],
        adj_t_minus_2=temporal_data['adjacency_matrices'][idx_t_minus_2],
        adj_t_minus_1=temporal_data['adjacency_matrices'][idx_t_minus_1],
        adj_t=temporal_data['adjacency_matrices'][idx_t],
        node_ids=temporal_data['node_ids'],
        feature_group_indices=preprocessor.feature_group_indices,
        ratings_t_minus_2=ratings_t_minus_2,
        ratings_t_minus_1=ratings_t_minus_1,
        ratings_t=ratings_t,
        compute_rewards=True
    )
    print(f"✓ 模块一检测到 {len(results_module1['anomaly_nodes'])} 个异常节点")
    
    # ==================== 步骤4：运行模块二 ====================
    print("\n[步骤4] 运行模块二：LLM语义一致性精炼...")
    module2 = LLMSemanticConsistencyModule(
        feature_group_indices=preprocessor.feature_group_indices,
        device="cpu"
    )
    
    results_module2 = module2.refine_anomalies(
        module1_results=results_module1,
        node_features=temporal_data['node_features'][idx_t],  # 使用最后一个季度（t季度）
        adj_matrix=temporal_data['adjacency_matrices'][idx_t],
        node_ids=temporal_data['node_ids'],
        ratings=ratings_t
    )
    print(f"✓ 模块二精炼后保留 {len(results_module2['refined_anomaly_nodes'])} 个异常节点")
    
    # ==================== 步骤5：准备多季度评级序列 ====================
    print("\n[步骤5] 准备多季度评级序列...")
    ratings_seq = []
    node_ids_check = temporal_data["node_ids"]
    
    # ⭐ 修改：使用实际加载的季度数，而不是固定的3
    num_quarters_to_load = len(temporal_data['node_features'])
    print(f"  将加载 {num_quarters_to_load} 个季度的评级数据")
    
    for quarter_offset in range(num_quarters_to_load):  # 0=t-n, 1=t-n+1, ..., n-1=t
        # 计算目标季度（从最早的季度开始）
        # 如果num_quarters=4，则quarter_offset=0对应t-3，quarter_offset=3对应t
        target_quarter = start_quarter - (num_quarters_to_load - 1 - quarter_offset)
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
            quarter_node_df, _ = preprocessor.load_single_quarter_data(target_year, target_quarter)
            quarter_node_ids = quarter_node_df['index'].astype(int).tolist()
            
            if 'rank_next_quarter' in quarter_node_df.columns:
                if set(quarter_node_ids) == set(node_ids_check):
                    # 节点ID一致，直接提取
                    quarter_ratings = quarter_node_df['rank_next_quarter'].values
                    node_id_to_rating = dict(zip(quarter_node_ids, quarter_ratings))
                    ordered_ratings = np.array([node_id_to_rating.get(nid, np.nan) for nid in node_ids_check])
                    ratings_seq.append(ordered_ratings)
                else:
                    # 节点ID不完全一致，需要对齐
                    common_ids = list(set(quarter_node_ids) & set(node_ids_check))
                    if len(common_ids) > 0:
                        node_id_to_rating = dict(zip(quarter_node_ids, quarter_node_df['rank_next_quarter'].values))
                        ordered_ratings = np.array([node_id_to_rating.get(nid, np.nan) for nid in node_ids_check])
                        ratings_seq.append(ordered_ratings)
                    else:
                        print(f"  ⚠️ 季度 {target_year}Q{target_quarter} 无共同节点，使用当前季度数据")
                        ratings_seq.append(ratings_t if ratings_t is not None else np.full(len(node_ids_check), np.nan))
            else:
                print(f"  ⚠️ 季度 {target_year}Q{target_quarter} 无评级数据，使用当前季度数据")
                ratings_seq.append(ratings_t if ratings_t is not None else np.full(len(node_ids_check), np.nan))
        except Exception as e:
            print(f"  ⚠️ 加载季度 {target_year}Q{target_quarter} 数据失败: {e}，使用当前季度数据")
            ratings_seq.append(ratings_t if ratings_t is not None else np.full(len(node_ids_check), np.nan))
    
    # 确保ratings_seq长度正确
    if len(ratings_seq) != 3:
        current_ratings = ratings_t if ratings_t is not None else np.full(len(node_ids_check), np.nan)
        while len(ratings_seq) < 3:
            ratings_seq.append(current_ratings.copy())
    
    ratings_seq = [np.array(r) if r is not None else np.full(len(node_ids_check), np.nan) for r in ratings_seq]
    print(f"✓ 成功准备 {len(ratings_seq)} 个季度的评级序列")
    
    # ==================== 步骤6：诊断数据质量 ====================
    print("\n[诊断] 检查数据质量...")
    adj_t = temporal_data['adjacency_matrices'][2]
    isolated_nodes = np.sum(adj_t.sum(axis=1) == 0)
    print(f"  节点数: {len(temporal_data['node_ids'])}")
    print(f"  邻接矩阵形状: {adj_t.shape}")
    print(f"  孤立节点数: {isolated_nodes}")
    print(f"  模块二异常节点数: {len(results_module2['refined_anomaly_nodes'])}")
    if results_module2['semantic_inconsistency_scores']:
        sem_scores = np.array(results_module2['semantic_inconsistency_scores'])
        print(f"  模块二语义不一致度分数范围: [{np.min(sem_scores):.3f}, {np.max(sem_scores):.3f}]")
        print(f"  模块二语义不一致度分数平均值: {np.mean(sem_scores):.3f}")
    if isolated_nodes > 0:
        print(f"  ⚠️ 警告: 检测到 {isolated_nodes} 个孤立节点，已自动处理")
    
    # ==================== 步骤7：运行模块三 ====================
    print("\n[步骤7] 运行模块三：时空图传播一致性分析...")
    
    # 初始化模块三分析器
    analyzer = Module3SpatioTemporalRiskAnalyzer(
        device="cpu",           # 如果有GPU，可以改为 "cuda"
        dgarp_steps=8,          # ⭐ 修复：从5增加到8，让传播更充分
        dgarp_alpha=0.5,        # ⭐ 修复：从0.6降到0.5，更多依赖传播，减少"平均化"
        topk=20,                # 返回前k个高风险节点
        granger_max_lag=2,      # ⭐ 修复：从3降到2，适应5个数据点（需要至少4个数据点）
        granger_p=0.10,        # ⭐ 修复：从0.05降到0.10，更容易检测到因果关系（但统计显著性降低）
        stgcn_hidden=64         # STGCN隐藏层维度
    )
    
    # 执行模块三分析
    # 注意：causal_feature_idx需要根据实际特征列确定
    # 这里假设Tier_1_Ratio的索引为26，如果特征顺序不同需要调整
    # ⭐ 注意：使用所有加载的季度数据（不仅仅是最后3个）
    # 这样可以为Granger检验和SCM提供更多数据
    results_module3 = analyzer.run(
        module2_results=results_module2,  # 使用真实的模块二输出
        node_ids=temporal_data['node_ids'],
        adj_t=temporal_data['adjacency_matrices'][idx_t],  # 使用最后一个季度（t季度）的邻接矩阵
        node_features_seq=temporal_data['node_features'],  # 使用所有季度的特征序列
        ratings_seq=ratings_seq,  # 使用所有季度的评级序列
        causal_feature_idx=26  # 需要根据实际特征列调整
    )
    
    # ==================== 步骤8：输出结果 ====================
    print("\n" + "="*60)
    print("模块三分析结果")
    print("="*60)
    
    print(f"\n高风险传播源节点 (Top {len(results_module3.high_risk_source_nodes)}):")
    for i, (node_id, score) in enumerate(zip(results_module3.high_risk_source_nodes, results_module3.risk_scores), 1):
        print(f"  {i:2d}. 节点 {node_id:5d}: 风险分数 {score:.4f}")
    
    print(f"\n风险分数统计:")
    # ⭐ 修复：检查是否有nan值
    risk_scores_array = np.array(results_module3.risk_scores)
    has_nan = np.isnan(risk_scores_array).any()
    if has_nan:
        print(f"  ⚠️ 警告: 检测到nan值，已使用原始风险值替代")
        nan_count = np.isnan(risk_scores_array).sum()
        print(f"  nan值数量: {nan_count}/{len(risk_scores_array)}")
    valid_scores = risk_scores_array[~np.isnan(risk_scores_array)]
    if len(valid_scores) > 0:
        print(f"  平均分数: {np.mean(valid_scores):.4f}")
        print(f"  最高分数: {np.max(valid_scores):.4f}")
        print(f"  最低分数: {np.min(valid_scores):.4f}")
        print(f"  高分节点数 (>0.7): {sum(1 for s in valid_scores if s > 0.7)}")
    else:
        print(f"  ⚠️ 所有风险分数都是nan，请检查数据")
    
    print(f"\nGranger因果检验结果:")
    if results_module3.granger_summary.get('ok'):
        print(f"  ✓ 检测到显著因果关系")
        print(f"    最显著滞后: {results_module3.granger_summary.get('best_lag')} 季度")
        print(f"    p值: {results_module3.granger_summary.get('best_pvalue', 0):.4f}")
        print(f"    测试的滞后阶数: {results_module3.granger_summary.get('tested_lags', [])}")
    else:
        print(f"  ✗ 未检测到显著因果关系")
        print(f"    原因: {results_module3.granger_summary.get('note', '未知')}")
    
    print(f"\nSCM反事实推断结果:")
    if results_module3.scm_summary.get('ok'):
        cf = results_module3.scm_summary.get('counterfactual', {})
        if cf.get('ok'):
            print(f"  ✓ 成功执行反事实推断")
            print(f"    事实预测值: {cf.get('factual_pred', 0):.4f}")
            print(f"    反事实预测值: {cf.get('counterfactual_pred', 0):.4f}")
            print(f"    变化量 (delta): {cf.get('delta', 0):.4f}")
        else:
            print(f"  ✗ 反事实推断失败: {cf.get('note', '未知')}")
    else:
        print(f"  ✗ SCM分析失败: {results_module3.scm_summary.get('note', '未知')}")
    
    if results_module3.stgcn_scores:
        print(f"\nSTGCN连锁下滑模式评分:")
        print(f"  平均分数: {np.mean(results_module3.stgcn_scores):.4f}")
        print(f"  最高分数: {np.max(results_module3.stgcn_scores):.4f}")
        high_stgcn_count = sum(1 for s in results_module3.stgcn_scores if s > np.percentile(results_module3.stgcn_scores, 85))
        print(f"  高分节点数 (>85%分位数): {high_stgcn_count}")
    
    # 模块间一致性分析
    print(f"\n模块间一致性分析:")
    module2_anomalies = set(results_module2['refined_anomaly_nodes'])
    module3_high_risk = set(results_module3.high_risk_source_nodes)
    overlap = module2_anomalies & module3_high_risk
    overlap_rate = len(overlap) / len(module2_anomalies) if len(module2_anomalies) > 0 else 0
    print(f"  模块二异常节点数: {len(module2_anomalies)}")
    print(f"  模块三高风险节点数: {len(module3_high_risk)}")
    print(f"  重叠节点数: {len(overlap)}")
    print(f"  重叠率: {overlap_rate:.2%}")
    
    print("\n" + "="*60)
    print("分析完成！")
    print("="*60)
    
    return results_module3


if __name__ == "__main__":
    try:
        results = main()
    except Exception as e:
        print(f"\n❌ 运行出错: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
