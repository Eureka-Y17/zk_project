"""
测试不同num_quarters参数的效果
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_preprocessing import DataPreprocessor

print("=" * 80)
print("测试不同num_quarters参数的效果")
print("=" * 80)

preprocessor = DataPreprocessor(data_path=None)

# 测试不同的num_quarters值
test_cases = [
    (2022, 1, 3),   # 当前设置
    (2022, 1, 4),   # 增加1个季度
    (2022, 1, 5),   # 增加2个季度
    (2022, 1, 6),   # 增加3个季度
]

for start_year, start_quarter, num_quarters in test_cases:
    print(f"\n{'='*80}")
    print(f"测试: start_year={start_year}, start_quarter={start_quarter}, num_quarters={num_quarters}")
    print(f"{'='*80}")
    
    try:
        temporal_data = preprocessor.prepare_temporal_data(
            start_year=start_year,
            start_quarter=start_quarter,
            num_quarters=num_quarters
        )
        
        print(f"[成功] 成功加载数据")
        print(f"  节点特征数量: {len(temporal_data['node_features'])}")
        print(f"  邻接矩阵数量: {len(temporal_data['adjacency_matrices'])}")
        print(f"  评级数据数量: {len(temporal_data['ratings'])}")
        
        # 计算实际加载的季度
        loaded_quarters = []
        for i in range(num_quarters):
            target_quarter = start_quarter - (num_quarters - 1 - i)
            target_year = start_year
            
            # 处理跨年情况
            while target_quarter < 1:
                target_quarter += 4
                target_year -= 1
            while target_quarter > 4:
                target_quarter -= 4
                target_year += 1
            
            loaded_quarters.append(f"{target_year}Q{target_quarter}")
        
        print(f"  实际加载的季度: {' → '.join(loaded_quarters)}")
        print(f"  最后一个季度（检测目标）: {loaded_quarters[-1]}")
        
        # 检查数据形状
        if temporal_data['node_features']:
            print(f"  节点特征形状: {[f.shape for f in temporal_data['node_features']]}")
        if temporal_data['adjacency_matrices']:
            print(f"  邻接矩阵形状: {[a.shape for a in temporal_data['adjacency_matrices']]}")
        
    except Exception as e:
        print(f"[失败] 加载失败: {e}")
        import traceback
        traceback.print_exc()

print(f"\n{'='*80}")
print("测试完成")
print(f"{'='*80}")
