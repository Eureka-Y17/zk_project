"""
测试评级下调标签加载
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from crisis_labels import CrisisLabelLoader
from data_preprocessing import DataPreprocessor

print("=" * 80)
print("测试评级下调标签加载")
print("=" * 80)

# 初始化
loader = CrisisLabelLoader()
preprocessor = DataPreprocessor(data_path=None)

# 加载2023Q4的数据
year = 2023
quarter = 4

try:
    node_df, _ = preprocessor.load_single_quarter_data(year, quarter)
    node_ids = node_df['index'].astype(int).tolist() if 'index' in node_df.columns else list(range(len(node_df)))
    node_names = node_df.get('index', node_df.index).tolist() if 'index' in node_df.columns else None
    
    print(f"\n节点数: {len(node_ids)}")
    print(f"节点ID范围: {min(node_ids)} - {max(node_ids)}")
    
    # 测试评级下调标签
    print(f"\n测试评级下调标签（{year}Q{quarter}）:")
    rating_labels = loader.load_rating_based_labels(
        year, quarter, node_ids,
        rating_drop_threshold=0.5,
        rating_low_threshold=3.0,
        lookback_quarters=2
    )
    
    print(f"检测到的异常节点数: {len(rating_labels['anomaly_nodes'])}")
    print(f"描述: {rating_labels['description']}")
    
    if len(rating_labels['anomaly_nodes']) > 0:
        print(f"前10个异常节点ID: {rating_labels['anomaly_nodes'][:10]}")
    else:
        print("没有检测到异常节点")
        print("\n检查评级数据...")
        
        # 检查评级数据
        print(f"数据列名: {list(node_df.columns)[:20]}")  # 显示前20个列名
        
        # 尝试查找评级相关的列
        rating_cols = [col for col in node_df.columns if 'rank' in col.lower() or 'rating' in col.lower()]
        print(f"评级相关列: {rating_cols}")
        
        if 'rank_next_quarter' in node_df.columns:
            import pandas as pd
            ratings = node_df['rank_next_quarter'].values
            print(f"评级数据统计:")
            print(f"  - 非NaN值数量: {sum(~pd.isna(ratings))}")
            if sum(~pd.isna(ratings)) > 0:
                valid_ratings = ratings[~pd.isna(ratings)]
                print(f"  - 评级范围: {valid_ratings.min():.2f} - {valid_ratings.max():.2f}")
                print(f"  - 评级>=3.0的数量: {sum(valid_ratings >= 3.0)}")
                print(f"  - 评级>=3.5的数量: {sum(valid_ratings >= 3.5)}")
        else:
            print("数据中没有'rank_next_quarter'列")
    
    # 测试完整标签
    print(f"\n测试完整标签（包含危机事件和评级下调）:")
    ground_truth = loader.get_ground_truth(
        year, quarter, node_ids, node_names,
        use_rating_labels=True,
        rating_drop_threshold=0.5,
        rating_low_threshold=3.0
    )
    
    print(f"总异常节点数: {len(ground_truth['anomaly_nodes'])}")
    print(f"描述: {ground_truth['description']}")
    
except Exception as e:
    print(f"错误: {e}")
    import traceback
    traceback.print_exc()
