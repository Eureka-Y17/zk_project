"""
调试评级下调标签加载问题
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from crisis_labels import CrisisLabelLoader
from data_preprocessing import DataPreprocessor

print("=" * 80)
print("调试评级下调标签加载")
print("=" * 80)

# 初始化（使用与module1_agent_detection_new.py相同的逻辑）
preprocessor = DataPreprocessor(data_path=None)
loader = CrisisLabelLoader(data_path=None)

print(f"\nDataPreprocessor数据路径: {preprocessor.data_path}")
print(f"CrisisLabelLoader数据路径: {loader.data_path}")

# 测试2023Q4（与module1_agent_detection_new.py相同）
year = 2023
quarter = 4

print(f"\n测试季度: {year}Q{quarter}")

# 加载节点数据
try:
    node_df, _ = preprocessor.load_single_quarter_data(year, quarter)
    node_ids = node_df['index'].astype(int).tolist() if 'index' in node_df.columns else list(range(len(node_df)))
    node_names = node_df.get('index', node_df.index).tolist() if 'index' in node_df.columns else None
    
    print(f"\n节点数: {len(node_ids)}")
    print(f"节点ID范围: {min(node_ids)} - {max(node_ids)}")
    
    # 检查数据文件中是否有评级列
    print(f"\n数据文件列名检查:")
    import pandas as pd
    import numpy as np
    if 'rank_next_quarter' in node_df.columns:
        print(f"  [OK] 找到 'rank_next_quarter' 列")
        ratings = node_df['rank_next_quarter'].values
        valid_ratings = ratings[~pd.isna(ratings)]
        print(f"  - 有效评级数: {len(valid_ratings)}")
        if len(valid_ratings) > 0:
            print(f"  - 评级范围: [{np.min(valid_ratings):.2f}, {np.max(valid_ratings):.2f}]")
    else:
        print(f"  [X] 未找到 'rank_next_quarter' 列")
        print(f"  - 可用列名（前20个）: {list(node_df.columns)[:20]}")
    
    # 测试评级下调标签加载
    print(f"\n测试评级下调标签加载:")
    rating_labels = loader.load_rating_based_labels(
        year, quarter, node_ids,
        rating_drop_threshold=0.5,
        rating_low_threshold=3.0,
        lookback_quarters=2
    )
    
    print(f"  描述: {rating_labels['description']}")
    print(f"  检测到的异常节点数: {len(rating_labels['anomaly_nodes'])}")
    
    if len(rating_labels['anomaly_nodes']) > 0:
        print(f"  前10个异常节点ID: {rating_labels['anomaly_nodes'][:10]}")
    else:
        print(f"  ⚠️ 没有检测到异常节点")
        
        # 检查历史季度数据
        print(f"\n检查历史季度数据:")
        for q_offset in [1, 2]:
            target_quarter = quarter - q_offset
            target_year = year
            while target_quarter < 1:
                target_quarter += 4
                target_year -= 1
            
            hist_file = os.path.join(loader.data_path, "nodes", f"{target_year}Q{target_quarter}.csv")
            print(f"  {target_year}Q{target_quarter}: {os.path.exists(hist_file)}")
            if os.path.exists(hist_file):
                try:
                    import pandas as pd
                    df_hist = pd.read_csv(hist_file)
                    if 'rank_next_quarter' in df_hist.columns:
                        print(f"    [OK] 有 'rank_next_quarter' 列")
                    else:
                        print(f"    [X] 没有 'rank_next_quarter' 列")
                except Exception as e:
                    print(f"    ⚠️ 读取失败: {e}")
    
    # 测试完整标签
    print(f"\n测试完整标签（get_ground_truth）:")
    ground_truth = loader.get_ground_truth(
        year, quarter, node_ids, node_names,
        use_rating_labels=True,
        rating_drop_threshold=0.5,
        rating_low_threshold=3.0
    )
    
    print(f"  描述: {ground_truth['description']}")
    print(f"  总异常节点数: {len(ground_truth['anomaly_nodes'])}")
    
except Exception as e:
    print(f"错误: {e}")
    import traceback
    traceback.print_exc()
