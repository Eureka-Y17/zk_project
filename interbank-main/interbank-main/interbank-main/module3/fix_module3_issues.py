"""
模块三问题修复脚本
解决三个问题：
1. 风险分数接近的问题
2. Granger检验被跳过的问题
3. SCM delta=0的问题
"""

import sys
import os
import numpy as np

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, "module1"))
sys.path.insert(0, os.path.join(project_root, "module3"))

from module3.module3_spatiotemporal_risk import Module3SpatioTemporalRiskAnalyzer, GrangerCausalityAnalyzer


def diagnose_risk_scores(module2_results, num_nodes):
    """
    诊断风险分数接近的问题
    """
    print("\n" + "="*60)
    print("诊断1：风险分数接近问题")
    print("="*60)
    
    sem_scores = np.array(module2_results.get("semantic_inconsistency_scores", [0.0] * num_nodes))
    refined_nodes = module2_results.get("refined_anomaly_nodes", [])
    
    print(f"\n语义不一致度分数统计:")
    print(f"  最小值: {np.min(sem_scores):.6f}")
    print(f"  最大值: {np.max(sem_scores):.6f}")
    print(f"  平均值: {np.mean(sem_scores):.6f}")
    print(f"  标准差: {np.std(sem_scores):.6f}")
    print(f"  中位数: {np.median(sem_scores):.6f}")
    
    if len(refined_nodes) > 0:
        refined_scores = sem_scores[refined_nodes]
        print(f"\n异常节点分数统计:")
        print(f"  异常节点数: {len(refined_nodes)}")
        print(f"  最小值: {np.min(refined_scores):.6f}")
        print(f"  最大值: {np.max(refined_scores):.6f}")
        print(f"  平均值: {np.mean(refined_scores):.6f}")
        print(f"  标准差: {np.std(refined_scores):.6f}")
    
    # 计算初始风险r0（模拟模块三的计算）
    r0 = sem_scores.copy()
    if len(refined_nodes) > 0:
        bonus = np.zeros_like(r0)
        for i in refined_nodes:
            if 0 <= i < num_nodes:
                bonus[i] = 0.2
        r0 = np.clip(r0 + bonus, 0.0, 1.0)
    
    print(f"\n初始风险r0统计（模拟模块三计算）:")
    print(f"  最小值: {np.min(r0):.6f}")
    print(f"  最大值: {np.max(r0):.6f}")
    print(f"  平均值: {np.mean(r0):.6f}")
    print(f"  标准差: {np.std(r0):.6f}")
    print(f"  差异范围: {np.max(r0) - np.min(r0):.6f}")
    
    # 判断问题
    if np.std(r0) < 0.05:
        print(f"\n⚠️ 问题诊断: 初始风险差异太小（标准差<0.05）")
        print(f"  建议: 增强异常节点的风险分数，或检查模块二的输出")
    else:
        print(f"\n✓ 初始风险差异正常")


def diagnose_granger_test(ratings_seq_len, max_lag=3):
    """
    诊断Granger检验被跳过的问题
    """
    print("\n" + "="*60)
    print("诊断2：Granger检验被跳过问题")
    print("="*60)
    
    required_len = max_lag + 2
    print(f"\n数据要求:")
    print(f"  当前序列长度: {ratings_seq_len}")
    print(f"  max_lag: {max_lag}")
    print(f"  需要的最小长度: {required_len} (max_lag + 2)")
    
    if ratings_seq_len < required_len:
        print(f"\n❌ 问题诊断: 序列长度不足")
        print(f"  当前: {ratings_seq_len} < 需要: {required_len}")
        print(f"\n解决方案:")
        print(f"  方案1: 降低max_lag到 {ratings_seq_len - 2}（需要至少{ratings_seq_len}个数据点）")
        print(f"  方案2: 提供至少{required_len}个季度的数据")
        print(f"  方案3: 修改Granger检验的数据要求（降低到max_lag+1）")
    else:
        print(f"\n✓ 序列长度满足要求")


def diagnose_scm_delta(scm_model, X, y, causal_feature_idx):
    """
    诊断SCM delta=0的问题
    """
    print("\n" + "="*60)
    print("诊断3：SCM delta=0问题")
    print("="*60)
    
    if scm_model.w is None:
        print("\n⚠️ SCM模型未拟合")
        return
    
    print(f"\nSCM模型信息:")
    print(f"  权重形状: {scm_model.w.shape}")
    print(f"  偏置项: {scm_model.b:.6f}")
    print(f"  L2正则化系数: {scm_model.l2}")
    
    print(f"\n因果特征信息:")
    print(f"  特征索引: {causal_feature_idx}")
    print(f"  特征权重: {scm_model.w[causal_feature_idx]:.6f}")
    
    # 检查特征值
    if len(X) > 0:
        base_value = X[-1][causal_feature_idx]
        print(f"  基础特征值: {base_value:.6f}")
        
        # 计算干预值
        if abs(base_value) < 1e-6:
            intervene_value = base_value + 0.1
        else:
            intervene_value = base_value * 1.2
        
        print(f"  干预后特征值: {intervene_value:.6f}")
        print(f"  变化量: {intervene_value - base_value:.6f}")
        print(f"  变化百分比: {(intervene_value - base_value) / abs(base_value) * 100:.2f}%")
        
        # 计算理论delta
        theoretical_delta = scm_model.w[causal_feature_idx] * (intervene_value - base_value)
        print(f"\n理论delta（权重 × 变化量）: {theoretical_delta:.6f}")
        
        # 判断问题
        if abs(scm_model.w[causal_feature_idx]) < 1e-6:
            print(f"\n❌ 问题诊断: 因果特征权重接近0")
            print(f"  权重: {scm_model.w[causal_feature_idx]:.6f}")
            print(f"  建议: 检查特征选择，或降低L2正则化系数")
        elif abs(intervene_value - base_value) < 1e-6:
            print(f"\n❌ 问题诊断: 干预幅度太小")
            print(f"  变化量: {intervene_value - base_value:.6f}")
            print(f"  建议: 增加干预幅度（例如提高到1.5倍）")
        elif abs(theoretical_delta) < 1e-4:
            print(f"\n⚠️ 问题诊断: 理论delta很小（可能是数值精度问题）")
            print(f"  理论delta: {theoretical_delta:.6f}")
            print(f"  建议: 增加干预幅度或检查模型拟合质量")
        else:
            print(f"\n✓ 理论delta正常，问题可能在模型拟合或预测阶段")
    
    # 检查权重分布
    print(f"\n权重分布（绝对值排序Top 5）:")
    top5_idx = np.argsort(np.abs(scm_model.w))[-5:][::-1]
    for idx in top5_idx:
        print(f"  特征{idx}: {scm_model.w[idx]:.6f}")


if __name__ == "__main__":
    print("模块三问题诊断脚本")
    print("="*60)
    print("\n注意：本脚本需要先运行模块三才能进行诊断")
    print("请先运行 run_module3_only.py，然后使用本脚本分析结果")
