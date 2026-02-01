"""
检查数据集中的评级数据（rank_next_quarter）
连续测试32个季度（2016Q1-2023Q4），统计哪些季度有评级数据，哪些没有
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from data_preprocessing import DataPreprocessor

print("=" * 80)
print("评级数据检查 - 32个季度（2016Q1-2023Q4）")
print("=" * 80)

# 初始化预处理器
preprocessor = DataPreprocessor(data_path=None)  # 使用相对路径

# 检查32个季度（2016Q1到2023Q4）
start_year = 2016
end_year = 2023
all_ratings_data = {}
quarters_with_rating = []
quarters_without_rating = []
quarters_failed = []

print(f"\n1. 检查所有季度的评级数据：")
print("-" * 80)

for year in range(start_year, end_year + 1):
    for quarter in range(1, 5):
        quarter_key = f"{year}Q{quarter}"
        try:
            node_df, _ = preprocessor.load_single_quarter_data(year, quarter)
            
            if 'rank_next_quarter' in node_df.columns:
                ratings = node_df['rank_next_quarter'].values
                valid_ratings = ratings[~np.isnan(ratings)]
                
                if len(valid_ratings) > 0:
                    quarters_with_rating.append(quarter_key)
                    all_ratings_data[quarter_key] = ratings
                    print(f"  {quarter_key}: [有评级] 有效评级数: {len(valid_ratings)}/{len(node_df)} ({len(valid_ratings)/len(node_df)*100:.1f}%), "
                          f"范围: [{np.min(valid_ratings):.2f}, {np.max(valid_ratings):.2f}]")
                else:
                    quarters_without_rating.append(quarter_key)
                    all_ratings_data[quarter_key] = None
                    print(f"  {quarter_key}: [有列但无数据] 所有评级都是NaN")
            else:
                quarters_without_rating.append(quarter_key)
                all_ratings_data[quarter_key] = None
                print(f"  {quarter_key}: [无评级列] 缺少 rank_next_quarter 列")
                
        except FileNotFoundError:
            quarters_failed.append(quarter_key)
            all_ratings_data[quarter_key] = None
            print(f"  {quarter_key}: [文件不存在]")
        except Exception as e:
            quarters_failed.append(quarter_key)
            all_ratings_data[quarter_key] = None
            print(f"  {quarter_key}: [加载失败] {str(e)[:50]}")

# 统计汇总
print(f"\n\n2. 统计汇总：")
print("-" * 80)
print(f"  总季度数: 32")
print(f"  有评级数据的季度: {len(quarters_with_rating)} 个")
print(f"  无评级数据的季度: {len(quarters_without_rating)} 个")
print(f"  加载失败的季度: {len(quarters_failed)} 个")

if len(quarters_with_rating) > 0:
    print(f"\n  有评级数据的季度列表:")
    for q in quarters_with_rating:
        print(f"    - {q}")

if len(quarters_without_rating) > 0:
    print(f"\n  无评级数据的季度列表:")
    for q in quarters_without_rating:
        print(f"    - {q}")

if len(quarters_failed) > 0:
    print(f"\n  加载失败的季度列表:")
    for q in quarters_failed:
        print(f"    - {q}")

# 按年份统计
print(f"\n\n3. 按年份统计：")
print("-" * 80)
for year in range(start_year, end_year + 1):
    year_quarters = [q for q in quarters_with_rating if q.startswith(str(year))]
    year_without = [q for q in quarters_without_rating if q.startswith(str(year))]
    year_failed = [q for q in quarters_failed if q.startswith(str(year))]
    
    print(f"  {year}年: 有评级 {len(year_quarters)}/4, 无评级 {len(year_without)}/4, 失败 {len(year_failed)}/4")
    if len(year_quarters) > 0:
        print(f"    有评级的季度: {', '.join([q.split('Q')[1] for q in year_quarters])}")

# 检查连续季度是否有评级数据（用于Agent3检测）
print(f"\n\n4. 连续季度评级数据检查（用于Agent3检测）：")
print("-" * 80)

# 找出所有有评级数据的连续3个季度组合
consecutive_triplets = []
for year in range(start_year, end_year + 1):
    for start_q in range(1, 3):  # Q1-Q2, Q2-Q3, Q3-Q4
        q1_key = f"{year}Q{start_q}"
        q2_key = f"{year}Q{start_q + 1}"
        q3_key = f"{year}Q{start_q + 2}"
        
        if q1_key in quarters_with_rating and q2_key in quarters_with_rating and q3_key in quarters_with_rating:
            consecutive_triplets.append((q1_key, q2_key, q3_key))
            print(f"  [OK] {q1_key} → {q2_key} → {q3_key}: 三个季度都有评级数据")

if len(consecutive_triplets) == 0:
    print(f"  [警告] 没有找到连续3个季度都有评级数据的组合")
    print(f"  [建议] Agent3可能需要使用历史季度（如有评级数据的季度）作为参考")

print("\n" + "=" * 80)
print("检查完成")
print("=" * 80)
