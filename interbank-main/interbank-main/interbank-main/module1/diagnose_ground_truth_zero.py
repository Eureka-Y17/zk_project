"""
诊断真实标签为0的问题
检查2022Q1的降级标签加载
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from crisis_labels import CrisisLabelLoader
from data_preprocessing import DataPreprocessor
import pandas as pd
import numpy as np

print("=" * 80)
print("诊断真实标签为0的问题")
print("=" * 80)

# 初始化
loader = CrisisLabelLoader(data_path=None)
preprocessor = DataPreprocessor(data_path=None)

# 测试2022Q1（与module1_agent_detection_new.py相同）
year = 2022
quarter = 1

print(f"\n测试季度: {year}Q{quarter}")

# 加载节点数据
try:
    node_df, _ = preprocessor.load_single_quarter_data(year, quarter)
    node_ids = node_df['index'].astype(int).tolist() if 'index' in node_df.columns else list(range(len(node_df)))
    
    print(f"节点数: {len(node_ids)}")
    print(f"节点ID范围: {min(node_ids)} - {max(node_ids)}")
    
    # 检查当前季度和下一季度的数据文件
    current_file = os.path.join(loader.data_path, "nodes", f"{year}Q{quarter}.csv")
    next_quarter = quarter + 1
    next_year = year
    if next_quarter > 4:
        next_quarter = 1
        next_year = year + 1
    
    print(f"\n检查数据文件:")
    print(f"  当前季度: {year}Q{quarter}")
    print(f"  文件路径: {current_file}")
    print(f"  文件存在: {os.path.exists(current_file)}")
    
    print(f"\n  下一季度: {next_year}Q{next_quarter}")
    next_file = os.path.join(loader.data_path, "nodes", f"{next_year}Q{next_quarter}.csv")
    print(f"  文件路径: {next_file}")
    print(f"  文件存在: {os.path.exists(next_file)}")
    
    if os.path.exists(current_file):
        df_current = pd.read_csv(current_file)
        print(f"\n当前季度数据:")
        print(f"  列数: {len(df_current.columns)}")
        print(f"  行数: {len(df_current)}")
        print(f"  是否有rank_next_quarter列: {'rank_next_quarter' in df_current.columns}")
        if 'rank_next_quarter' in df_current.columns:
            ratings_current = df_current['rank_next_quarter'].values
            valid_current = ratings_current[~pd.isna(ratings_current)]
            print(f"  有效评级数: {len(valid_current)}")
            if len(valid_current) > 0:
                print(f"  评级范围: [{np.min(valid_current):.2f}, {np.max(valid_current):.2f}]")
                rating_counts_current = pd.Series(valid_current).value_counts().sort_index()
                print(f"  评级分布:")
                for rating, count in rating_counts_current.items():
                    print(f"    等级 {int(rating)}: {count} 个节点")
    
    if os.path.exists(next_file):
        df_next = pd.read_csv(next_file)
        print(f"\n下一季度数据:")
        print(f"  列数: {len(df_next.columns)}")
        print(f"  行数: {len(df_next)}")
        print(f"  是否有rank_next_quarter列: {'rank_next_quarter' in df_next.columns}")
        if 'rank_next_quarter' in df_next.columns:
            ratings_next = df_next['rank_next_quarter'].values
            valid_next = ratings_next[~pd.isna(ratings_next)]
            print(f"  有效评级数: {len(valid_next)}")
            if len(valid_next) > 0:
                print(f"  评级范围: [{np.min(valid_next):.2f}, {np.max(valid_next):.2f}]")
                rating_counts_next = pd.Series(valid_next).value_counts().sort_index()
                print(f"  评级分布:")
                for rating, count in rating_counts_next.items():
                    print(f"    等级 {int(rating)}: {count} 个节点")
    
    # 测试降级标签
    print(f"\n测试降级标签:")
    downgrade_labels = loader.get_ground_truth_rating_downgrade(
        year, quarter, node_ids,
        downgrade_threshold=2.0,  # 与用户设置相同
        low_rating_threshold=3.0
    )
    
    print(f"  描述: {downgrade_labels['description']}")
    print(f"  检测到的异常节点数: {len(downgrade_labels['anomaly_nodes'])}")
    
    if len(downgrade_labels['anomaly_nodes']) == 0:
        print(f"\n⚠️ 没有检测到降级节点")
        
        # 手动检查降级情况
        if os.path.exists(current_file) and os.path.exists(next_file):
            df_current = pd.read_csv(current_file)
            df_next = pd.read_csv(next_file)
            
            if 'rank_next_quarter' in df_current.columns and 'rank_next_quarter' in df_next.columns:
                print(f"\n手动检查降级情况:")
                downgrade_count = 0
                low_rating_count = 0
                
                for idx in range(min(len(df_current), len(df_next), len(node_ids))):
                    current_rating = df_current.iloc[idx].get('rank_next_quarter', np.nan)
                    next_rating = df_next.iloc[idx].get('rank_next_quarter', np.nan)
                    
                    if not np.isnan(current_rating) and not np.isnan(next_rating):
                        rating_drop = next_rating - current_rating
                        
                        # 检查降级>=2个等级
                        if rating_drop >= 2.0:
                            downgrade_count += 1
                        
                        # 检查降到C级或D级
                        if next_rating >= 3.0:
                            low_rating_count += 1
                
                print(f"  降级>=2个等级的节点数: {downgrade_count}")
                print(f"  降到C级或D级的节点数: {low_rating_count}")
                print(f"  应该检测到的异常节点数: {downgrade_count + low_rating_count}")
    
    # 测试完整标签
    print(f"\n测试完整标签（get_ground_truth）:")
    ground_truth = loader.get_ground_truth(
        year, quarter, node_ids, None,
        use_rating_labels=True,
        use_downgrade=True,
        downgrade_threshold=2.0,
        low_rating_threshold=3.0
    )
    
    print(f"  描述: {ground_truth['description']}")
    print(f"  总异常节点数: {len(ground_truth['anomaly_nodes'])}")
    
except Exception as e:
    print(f"错误: {e}")
    import traceback
    traceback.print_exc()
