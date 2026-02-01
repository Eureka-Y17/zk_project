"""
修复module2_semantic_consistency.py中的导入路径问题
运行此脚本会自动修复示例代码中的导入路径
"""
import os
import re

def fix_module2_imports():
    """修复模块二的导入路径"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    target_file = os.path.join(script_dir, "module2_semantic_consistency.py")
    
    if not os.path.exists(target_file):
        print(f"错误: 找不到文件 {target_file}")
        return False
    
    # 读取文件内容
    with open(target_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 保存原始内容（备份）
    backup_file = target_file + ".backup"
    with open(backup_file, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"✓ 已创建备份文件: {backup_file}")
    
    # 修复1: 导入路径
    content = content.replace(
        "from data_preprocessing import DataPreprocessor",
        "from module1.data_preprocessing import DataPreprocessor"
    )
    content = content.replace(
        "from module1_agent_detection import MultiAgentDetector",
        "from module1.module1_agent_detection_new import MultiAgentDetector"
    )
    
    # 修复2: 路径设置
    old_path_setup = """    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # 根据你当前的工程结构，data_preprocessing.py 和 module1_agent_detection.py
    # 就在同一个目录下，因此直接这样导入即可"""
    
    new_path_setup = """    # 添加项目根目录到路径
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, project_root)
    sys.path.insert(0, os.path.join(project_root, "module1"))
    
    # 从module1导入（使用正确的文件名）"""
    
    content = content.replace(old_path_setup, new_path_setup)
    
    # 修复3: 数据路径
    content = content.replace(
        'data_path=r"D:\\VScodeprojects\\lunwenshuxie\\interbank-main\\datasets"',
        'data_path=None  # None表示使用相对路径（自动从当前文件位置计算）'
    )
    
    # 修复4: 添加数据路径输出
    content = content.replace(
        "    preprocessor = DataPreprocessor(\n        data_path=None  # None表示使用相对路径（自动从当前文件位置计算）\n    )",
        "    preprocessor = DataPreprocessor(\n        data_path=None  # None表示使用相对路径（自动从当前文件位置计算）\n    )\n    print(f\"数据路径: {preprocessor.data_path}\")"
    )
    
    # 修复5: 更新年份和季度（与module1保持一致）
    content = content.replace(
        "start_year=2016,\n        start_quarter=3,",
        "start_year=2022,\n        start_quarter=1,"
    )
    
    # 修复6: MultiAgentDetector参数
    old_detector = "    detector_module1 = MultiAgentDetector()"
    new_detector = """    detector_module1 = MultiAgentDetector(
        # 使用与module1_agent_detection_new.py中相同的参数
        degree_change_threshold=1.0,
        neighbor_overlap_threshold=0.25,
        min_degree=3,
        min_confidence=0.6,
        correlation_deviation_sigma=2.0,
        rating_jump_threshold=2,
        financial_improvement_threshold=0.10,
        top_k=None,
        top_percent=0.20,
        agent2_history_file="agent2_history.pkl",
        verbose=True
    )"""
    
    content = content.replace(old_detector, new_detector)
    
    # 修复7: 评级数据提取和传递
    old_ratings = """    temporal_data = preprocessor.prepare_temporal_data(
        start_year=2022,
        start_quarter=1,
        num_quarters=3
    )
    
    detector_module1 = MultiAgentDetector("""
    
    new_ratings = """    temporal_data = preprocessor.prepare_temporal_data(
        start_year=2022,
        start_quarter=1,
        num_quarters=3
    )
    
    # 从temporal_data中获取三个季度的评级数据（如果存在）
    ratings_list = temporal_data.get('ratings', [])
    if ratings_list is not None and len(ratings_list) >= 3:
        ratings_t_minus_2 = ratings_list[0]  # t-2季度
        ratings_t_minus_1 = ratings_list[1]  # t-1季度
        ratings_t = ratings_list[2]          # t季度
    else:
        # 如果没有完整的评级历史，则退化为仅使用当前季度
        ratings_t_minus_2 = None
        ratings_t_minus_1 = None
        ratings_t = ratings_list[0] if ratings_list is not None and len(ratings_list) > 0 else None
    
    detector_module1 = MultiAgentDetector("""
    
    content = content.replace(old_ratings, new_ratings)
    
    # 修复8: detect_anomalies调用中的评级参数
    old_detect_call = """        ratings_t=temporal_data.get('ratings')
    )"""
    
    new_detect_call = """        ratings_t_minus_2=ratings_t_minus_2,
        ratings_t_minus_1=ratings_t_minus_1,
        ratings_t=ratings_t,
        compute_rewards=True
    )"""
    
    content = content.replace(old_detect_call, new_detect_call)
    
    # 修复9: refine_anomalies调用中的评级参数
    old_refine_call = """        ratings=temporal_data.get('ratings')
    )"""
    
    new_refine_call = """        ratings=current_ratings
    )"""
    
    # 需要在refine_anomalies之前添加current_ratings定义
    content = content.replace(
        "    module2 = LLMSemanticConsistencyModule(\n        feature_group_indices=preprocessor.feature_group_indices,\n        device=\"cpu\"\n    )\n    \n    results_module2 = module2.refine_anomalies(",
        "    module2 = LLMSemanticConsistencyModule(\n        feature_group_indices=preprocessor.feature_group_indices,\n        device=\"cpu\"\n    )\n    \n    # 传递当前季度的评级数据（如果存在）\n    current_ratings = ratings_t if ratings_t is not None else None\n    \n    results_module2 = module2.refine_anomalies("
    )
    
    content = content.replace(old_refine_call, new_refine_call)
    
    # 修复10: 更新输出信息
    old_output = """    print(f"模块一检测到 {len(results_module1['anomaly_nodes'])} 个异常节点")
    print(f"模块二精炼后检测到 {len(results_module2['refined_anomaly_nodes'])} 个异常节点")
    print(f"平均语义不一致度分数: {np.mean(results_module2['semantic_inconsistency_scores']):.3f}")"""
    
    new_output = """    print(f"\\n=== 模块一模块二连接测试结果 ===")
    print(f"模块一检测到 {len(results_module1['anomaly_nodes'])} 个异常节点")
    print(f"模块二精炼后检测到 {len(results_module2['refined_anomaly_nodes'])} 个异常节点")
    if results_module2['semantic_inconsistency_scores']:
        print(f"平均语义不一致度分数: {np.mean(results_module2['semantic_inconsistency_scores']):.3f}")"""
    
    content = content.replace(old_output, new_output)
    
    # 写入修复后的内容
    try:
        with open(target_file, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"✓ 成功修复文件: {target_file}")
        return True
    except Exception as e:
        print(f"✗ 修复失败: {e}")
        # 恢复备份
        with open(backup_file, 'r', encoding='utf-8') as f:
            original_content = f.read()
        with open(target_file, 'w', encoding='utf-8') as f:
            f.write(original_content)
        print(f"✓ 已恢复原始文件")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("修复模块二导入路径")
    print("=" * 60)
    
    if fix_module2_imports():
        print("\n✓ 修复完成！")
        print("现在可以运行 module2_semantic_consistency.py 测试连接")
    else:
        print("\n✗ 修复失败，请手动检查文件")
