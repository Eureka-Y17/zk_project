"""
模块三独立运行脚本（跳过模块二）
直接使用模块一的输出作为模块三的输入，跳过耗时的模块二（LLM语义一致性验证）
"""

import sys
import os
import numpy as np

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, "module1"))

from module1.data_preprocessing import DataPreprocessor
from module1.module1_agent_detection_new import MultiAgentDetector
from module3.module3_spatiotemporal_risk import Module3SpatioTemporalRiskAnalyzer


def create_module2_mock_output(module1_results, num_nodes):
    """
    创建模块二的模拟输出（跳过实际的LLM处理）
    
    ⭐ 修复：根据异常类型分配不同的风险分数，避免所有异常节点都是1.0
    
    参数:
        module1_results: 模块一的输出结果
        num_nodes: 节点总数
        
    返回:
        module2_mock: 模拟的模块二输出
    """
    anomaly_nodes = module1_results.get('anomaly_nodes', [])
    confidence_scores = module1_results.get('confidence_scores', [])
    anomaly_types = module1_results.get('anomaly_types', {})  # 获取异常类型
    
    # ⭐ 修复：根据异常类型和置信度分数，给异常节点分配不同的风险分数
    semantic_scores = np.zeros(num_nodes, dtype=float)
    
    if len(confidence_scores) == num_nodes:
        base_scores = np.array(confidence_scores, dtype=float)
    else:
        base_scores = np.zeros(num_nodes, dtype=float)
    
    # ⭐ 修复：根据异常类型分配不同的风险分数
    # 不同类型的异常有不同的风险等级
    type_risk_map = {
        'structure_degree': 0.8,      # 结构异常（度数变化）：高风险
        'structure_neighbor': 0.7,    # 结构异常（邻居变化）：中高风险
        'temporal_rating_jump': 0.9,  # 时序异常（评级跳跃）：最高风险
        'mixed': 0.85,                # 混合异常：高风险
        'feature_deviation': 0.6,     # 特征异常：中风险
    }
    
    # 为异常节点分配风险分数
    for idx in anomaly_nodes:
        if 0 <= idx < num_nodes:
            # 获取异常类型
            anomaly_type = None
            for atype, nodes in anomaly_types.items():
                if idx in nodes:
                    anomaly_type = atype
                    break
            
            # 根据类型分配风险分数
            if anomaly_type and anomaly_type in type_risk_map:
                risk_score = type_risk_map[anomaly_type]
            else:
                # 如果没有类型信息，使用置信度分数或默认值
                if len(confidence_scores) == num_nodes and base_scores[idx] > 0:
                    risk_score = 0.5 + base_scores[idx] * 0.3  # 0.5-0.8之间
                else:
                    risk_score = 0.6  # 默认中风险
            
            semantic_scores[idx] = risk_score
    
    # ⭐ 修复：非异常节点使用较小的基础分数（而不是0）
    # 这样可以保持一定的差异，但异常节点明显更高
    non_anomaly_mask = np.ones(num_nodes, dtype=bool)
    non_anomaly_mask[anomaly_nodes] = False
    if len(confidence_scores) == num_nodes:
        semantic_scores[non_anomaly_mask] = base_scores[non_anomaly_mask] * 0.1  # 非异常节点分数较低
    else:
        semantic_scores[non_anomaly_mask] = 0.01  # 默认很小的分数
    
    # 归一化到[0, 1]（但保持异常节点明显更高）
    if semantic_scores.max() > semantic_scores.min():
        min_score = semantic_scores.min()
        max_score = semantic_scores.max()
        if max_score > min_score:
            semantic_scores = (semantic_scores - min_score) / (max_score - min_score)
    
    # 异常节点额外加分（模拟模块二的精炼效果）
    refined_anomaly_nodes = anomaly_nodes.copy()
    for idx in refined_anomaly_nodes:
        if 0 <= idx < num_nodes:
            # ⭐ 修复：根据当前分数，增加不同的bonus（而不是固定的0.2）
            # 分数越高，bonus越大，但不超过0.3
            current_score = semantic_scores[idx]
            if current_score > 0.8:
                bonus = 0.15  # 高分节点bonus较小，避免clip到1.0
            elif current_score > 0.5:
                bonus = 0.2   # 中高分节点bonus中等
            else:
                bonus = 0.25  # 低分节点bonus较大
            semantic_scores[idx] = np.clip(semantic_scores[idx] + bonus, 0.0, 1.0)
    
    module2_mock = {
        'refined_anomaly_nodes': refined_anomaly_nodes,
        'semantic_inconsistency_scores': semantic_scores.tolist(),
        'node_level_similarities': [0.0] * num_nodes,  # 占位
        'type_level_clustering': {},  # 占位
        'relation_level_mismatches': [0.0] * num_nodes  # 占位
    }
    
    return module2_mock


def main():
    """主函数：运行模块一和模块三（跳过模块二）"""
    
    print("="*60)
    print("模块三独立运行（跳过模块二）")
    print("="*60)
    print("\n注意：本脚本跳过模块二的LLM语义一致性验证，直接使用模块一的输出")
    print("这样可以大大加快运行速度，但会失去模块二的精炼效果\n")
    
    # ==================== 步骤1：数据准备 ====================
    print("[步骤1] 数据准备...")
    preprocessor = DataPreprocessor(data_path=None)  # 使用相对路径
    print(f"数据路径: {preprocessor.data_path}")
    
    # 准备时序数据（4个季度：t-3, t-2, t-1, t）
    # ⭐ 注意：增加到4个季度以支持Granger检验（max_lag=3时需要至少4个数据点）
    # 模块一、二只使用最后3个季度（t-2, t-1, t），所以不影响它们的结果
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
        # 使用最后3个季度（t-2, t-1, t）
        idx_t_minus_2 = num_quarters_loaded - 3
        idx_t_minus_1 = num_quarters_loaded - 2
        idx_t = num_quarters_loaded - 1
    else:
        # 如果不足3个季度，使用所有可用季度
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
    
    # ==================== 步骤4：创建模块二的模拟输出（跳过实际LLM处理） ====================
    print("\n[步骤4] 创建模块二的模拟输出（跳过LLM处理）...")
    num_nodes = len(temporal_data['node_ids'])
    results_module2_mock = create_module2_mock_output(results_module1, num_nodes)
    print(f"✓ 模拟模块二输出：保留 {len(results_module2_mock['refined_anomaly_nodes'])} 个异常节点")
    print(f"  语义不一致度分数范围: [{np.min(results_module2_mock['semantic_inconsistency_scores']):.3f}, {np.max(results_module2_mock['semantic_inconsistency_scores']):.3f}]")
    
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
    
    # 确保ratings_seq长度正确（应该等于num_quarters_to_load）
    if len(ratings_seq) != num_quarters_to_load:
        current_ratings = ratings_t if ratings_t is not None else np.full(len(node_ids_check), np.nan)
        while len(ratings_seq) < num_quarters_to_load:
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
    print(f"  模块一异常节点数: {len(results_module1['anomaly_nodes'])}")
    print(f"  模拟模块二异常节点数: {len(results_module2_mock['refined_anomaly_nodes'])}")
    sem_scores = np.array(results_module2_mock['semantic_inconsistency_scores'])
    print(f"  语义不一致度分数范围: [{np.min(sem_scores):.3f}, {np.max(sem_scores):.3f}]")
    print(f"  语义不一致度分数平均值: {np.mean(sem_scores):.3f}")
    print(f"  语义不一致度分数标准差: {np.std(sem_scores):.3f}")
    
    # ⭐ 新增：诊断初始风险分布
    refined_nodes = results_module2_mock['refined_anomaly_nodes']
    if len(refined_nodes) > 0:
        refined_scores = sem_scores[refined_nodes]
        print(f"\n  异常节点分数统计:")
        print(f"    最小值: {np.min(refined_scores):.3f}")
        print(f"    最大值: {np.max(refined_scores):.3f}")
        print(f"    平均值: {np.mean(refined_scores):.3f}")
        print(f"    标准差: {np.std(refined_scores):.3f}")
        
        # 计算初始风险r0（模拟模块三的计算）
        r0 = sem_scores.copy()
        bonus = np.zeros_like(r0)
        for i in refined_nodes:
            if 0 <= i < len(r0):
                bonus[i] = 0.2
        r0 = np.clip(r0 + bonus, 0.0, 1.0)
        print(f"\n  初始风险r0统计（模拟模块三计算）:")
        print(f"    最小值: {np.min(r0):.3f}")
        print(f"    最大值: {np.max(r0):.3f}")
        print(f"    平均值: {np.mean(r0):.3f}")
        print(f"    标准差: {np.std(r0):.3f}")
        print(f"    差异范围: {np.max(r0) - np.min(r0):.3f}")
        if np.std(r0) < 0.05:
            print(f"    ⚠️ 警告: 初始风险差异太小（标准差<0.05），可能导致传播后分数接近")
    
    # ⭐ 新增：诊断Granger检验数据要求（在创建analyzer之前，使用默认值）
    print(f"\n  Granger检验数据要求:")
    print(f"    当前序列长度: {len(ratings_seq)}")
    default_max_lag = 3  # 默认值，与analyzer初始化时一致
    min_required = max(default_max_lag + 1, 3)
    print(f"    默认max_lag: {default_max_lag}")
    print(f"    需要的最小长度: {min_required} (max_lag + 1, 至少3)")
    if len(ratings_seq) < min_required:
        print(f"    ⚠️ 警告: 序列长度不足，Granger检验可能被跳过")
        print(f"    建议: 将num_quarters增加到至少{min_required}个季度")
    
    if isolated_nodes > 0:
        print(f"  ⚠️ 警告: 检测到 {isolated_nodes} 个孤立节点，已自动处理")
    
    # ==================== 步骤7：运行模块三 ====================
    print("\n[步骤7] 运行模块三：时空图传播一致性分析...")
    
    # 初始化模块三分析器
    analyzer = Module3SpatioTemporalRiskAnalyzer(
        device="cpu",           # 如果有GPU，可以改为 "cuda"
        dgarp_steps=5,          # 风险传播步数
        dgarp_alpha=0.5,        # ⭐ 修复：从0.7降到0.5，增加传播效应，减少"平均化"
        topk=20,                # 返回前k个高风险节点
        granger_max_lag=2,      # ⭐ 修复：从3降到2，适应5个数据点（需要至少4个数据点）
        granger_p=0.05,         # Granger检验p值阈值
        stgcn_hidden=64         # STGCN隐藏层维度
    )
    
    # 执行模块三分析
    # 注意：causal_feature_idx需要根据实际特征列确定
    # 这里假设Tier_1_Ratio的索引为26，如果特征顺序不同需要调整
    # ⭐ 注意：使用所有加载的季度数据（不仅仅是最后3个）
    # 这样可以为Granger检验和SCM提供更多数据
    results_module3 = analyzer.run(
        module2_results=results_module2_mock,  # 使用模拟的模块二输出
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
    # 检查是否有nan值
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
        print(f"  标准差: {np.std(valid_scores):.4f}")
        print(f"  差异范围: {np.max(valid_scores) - np.min(valid_scores):.4f}")
        print(f"  高分节点数 (>0.7): {sum(1 for s in valid_scores if s > 0.7)}")
        
        # ⭐ 新增：诊断风险分数分布
        if results_module3.all_risk_scores is not None:
            all_scores = np.array(results_module3.all_risk_scores)
            print(f"\n  所有节点风险分数统计:")
            print(f"    最小值: {np.min(all_scores):.4f}")
            print(f"    最大值: {np.max(all_scores):.4f}")
            print(f"    平均值: {np.mean(all_scores):.4f}")
            print(f"    标准差: {np.std(all_scores):.4f}")
            print(f"    中位数: {np.median(all_scores):.4f}")
            print(f"    75%分位数: {np.percentile(all_scores, 75):.4f}")
            print(f"    95%分位数: {np.percentile(all_scores, 95):.4f}")
            
            # 判断风险分数是否接近
            if np.std(all_scores) < 0.05:
                print(f"\n  ⚠️ 警告: 所有节点的风险分数非常接近（标准差<0.05）")
                print(f"    可能原因:")
                print(f"      1. 初始风险差异小（检查语义不一致度分数）")
                print(f"      2. DGARP传播效应被'平均化'（尝试减小alpha或增加steps）")
                print(f"      3. 网络连接密集，风险被均匀传播")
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
        note = results_module3.granger_summary.get('note', '未知')
        print(f"    原因: {note}")
        # ⭐ 新增：提供修复建议
        if "序列长度不足" in note or "长度不一致" in note:
            print(f"\n  ⚠️ 修复建议:")
            print(f"    方案1: 降低max_lag到 {len(ratings_seq) - 1}（当前序列长度: {len(ratings_seq)}）")
            print(f"    方案2: 提供至少{analyzer.granger.max_lag + 1}个季度的数据")
            print(f"    方案3: 代码已修复，降低数据要求到max_lag+1，请重新运行")
    
    print(f"\nSCM反事实推断结果:")
    if results_module3.scm_summary.get('ok'):
        cf = results_module3.scm_summary.get('counterfactual', {})
        if cf.get('ok'):
            print(f"  ✓ 成功执行反事实推断")
            print(f"    事实预测值: {cf.get('factual_pred', 0):.4f}")
            print(f"    反事实预测值: {cf.get('counterfactual_pred', 0):.4f}")
            delta = cf.get('delta', 0)
            print(f"    变化量 (delta): {delta:.6f}")
            
            # ⭐ 新增：诊断delta=0的问题
            if abs(delta) < 1e-4:
                print(f"\n  ⚠️ 警告: delta接近0（干预效果不明显）")
                print(f"    可能原因:")
                print(f"      1. 因果特征权重为0或接近0（该特征与评级无关）")
                print(f"      2. 干预幅度太小（即使权重不为0，影响也很小）")
                print(f"      3. 数据量太少（只有3个季度），模型拟合不稳定")
                print(f"    修复建议:")
                print(f"      1. 检查SCM模型权重（代码已自动增加干预幅度）")
                print(f"      2. 尝试不同的因果特征索引（causal_feature_idx）")
                print(f"      3. 提供更多季度的数据以提高模型稳定性")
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
    module1_anomalies = set(results_module1['anomaly_nodes'])
    module2_mock_anomalies = set(results_module2_mock['refined_anomaly_nodes'])
    module3_high_risk = set(results_module3.high_risk_source_nodes)
    
    overlap_1_2 = module1_anomalies & module2_mock_anomalies
    overlap_2_3 = module2_mock_anomalies & module3_high_risk
    overlap_1_3 = module1_anomalies & module3_high_risk
    
    print(f"  模块一异常节点数: {len(module1_anomalies)}")
    print(f"  模拟模块二异常节点数: {len(module2_mock_anomalies)}")
    print(f"  模块三高风险节点数: {len(module3_high_risk)}")
    print(f"  模块一与模块二重叠: {len(overlap_1_2)} 个 (100%，因为使用模拟输出)")
    print(f"  模块二与模块三重叠: {len(overlap_2_3)} 个 ({100*len(overlap_2_3)/max(len(module2_mock_anomalies),1):.1f}%)")
    print(f"  模块一与模块三重叠: {len(overlap_1_3)} 个 ({100*len(overlap_1_3)/max(len(module1_anomalies),1):.1f}%)")
    
    print("\n" + "="*60)
    print("分析完成！")
    print("="*60)
    print("\n注意：本结果基于模块一的输出，跳过了模块二的LLM精炼步骤")
    print("如果需要更精确的结果，请运行完整的 run_module3.py（包含模块二）")
    
    return results_module3


if __name__ == "__main__":
    try:
        results = main()
    except Exception as e:
        print(f"\n❌ 运行出错: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
