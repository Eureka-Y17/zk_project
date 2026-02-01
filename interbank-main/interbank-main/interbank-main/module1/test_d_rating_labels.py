"""
测试D级标签加载
检查为什么真实标签为0
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from crisis_labels import CrisisLabelLoader
from data_preprocessing import DataPreprocessor
import pandas as pd
import numpy as np

print("=" * 80)
print("测试D级标签加载")
print("=" * 80)

# 初始化
loader = CrisisLabelLoader(data_path=None)
preprocessor = DataPreprocessor(data_path=None)

# 测试2022Q2（与module1_agent_detection_new.py相同）
year = 2022
quarter = 2

print(f"\n测试季度: {year}Q{quarter}")

# 加载节点数据
try:
    node_df, _ = preprocessor.load_single_quarter_data(year, quarter)
    node_ids = node_df['index'].astype(int).tolist() if 'index' in node_df.columns else list(range(len(node_df)))
    
    print(f"节点数: {len(node_ids)}")
    
    # 测试D级标签
    d_rating_labels = loader.get_ground_truth_d_rating(year, quarter, node_ids)
    
    print(f"\nD级标签结果:")
    print(f"  描述: {d_rating_labels['description']}")
    print(f"  检测到的异常节点数: {len(d_rating_labels['anomaly_nodes'])}")
    
    if len(d_rating_labels['anomaly_nodes']) == 0:
        print(f"\n⚠️ 没有检测到D级节点")
        
        # 检查下一季度的数据
        next_quarter = quarter + 1
        next_year = year
        if next_quarter > 4:
            next_quarter = 1
            next_year = year + 1
        
        print(f"\n检查下一季度数据: {next_year}Q{next_quarter}")
        next_file = os.path.join(loader.data_path, "nodes", f"{next_year}Q{next_quarter}.csv")
        print(f"  文件路径: {next_file}")
        print(f"  文件存在: {os.path.exists(next_file)}")
        
        if os.path.exists(next_file):
            df_next = pd.read_csv(next_file)
            print(f"  列名: {list(df_next.columns)[:10]}")
            
            if 'rank_next_quarter' in df_next.columns:
                ratings = df_next['rank_next_quarter'].values
                valid_ratings = ratings[~pd.isna(ratings)]
                print(f"  有效评级数: {len(valid_ratings)}")
                if len(valid_ratings) > 0:
                    print(f"  评级范围: [{np.min(valid_ratings):.2f}, {np.max(valid_ratings):.2f}]")
                    print(f"  评级分布:")
                    rating_counts = pd.Series(valid_ratings).value_counts().sort_index()
                    for rating, count in rating_counts.items():
                        print(f"    等级 {int(rating)}: {count} 个节点 ({count/len(valid_ratings)*100:.1f}%)")
                    
                    # 检查D级节点
                    d_rating_count = sum(valid_ratings == 4)
                    print(f"\n  D级（评级=4）节点数: {d_rating_count}")
                    if d_rating_count == 0:
                        print(f"  ⚠️ 下一季度没有D级节点，所以真实标签为0")
            else:
                print(f"  ⚠️ 下一季度数据文件没有'rank_next_quarter'列")
    
except Exception as e:
    print(f"错误: {e}")
    import traceback
    traceback.print_exc()
