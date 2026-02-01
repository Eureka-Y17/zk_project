"""
诊断Agent3 TypeError问题
检查评级数据的格式是否正确
"""
import numpy as np
import sys
import os

# 添加路径
sys.path.insert(0, os.path.dirname(__file__))

from data_preprocessing import DataPreprocessor

def diagnose_ratings_format():
    print("=" * 80)
    print("Agent3 TypeError 诊断工具")
    print("=" * 80)
    
    # 初始化
    preprocessor = DataPreprocessor(data_path=None)
    
    # 准备时序数据
    print("\n1. 准备时序数据...")
    try:
        temporal_data = preprocessor.prepare_temporal_data(
            start_year=2022,
            start_quarter=1,
            num_quarters=3
        )
        print("✓ 时序数据准备成功")
    except Exception as e:
        print(f"✗ 时序数据准备失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 检查ratings键
    print("\n2. 检查ratings数据:")
    ratings_list = temporal_data.get('ratings', [])
    
    print(f"  ratings类型: {type(ratings_list)}")
    print(f"  ratings长度: {len(ratings_list) if ratings_list is not None else 0}")
    
    if ratings_list is None:
        print("  ✗ ratings是None")
        return
    
    if len(ratings_list) == 0:
        print("  ✗ ratings列表为空")
        return
    
    # 检查每个季度的评级数据
    for i, ratings in enumerate(ratings_list):
        print(f"\n  季度 {i} (t-{2-i}):")
        print(f"    类型: {type(ratings)}")
        
        if ratings is None:
            print(f"    ✗ 评级数据是None")
            continue
        
        # 检查是否是标量
        if isinstance(ratings, (int, float, np.integer, np.floating)):
            print(f"    ❌ 问题: 评级数据是标量 ({ratings})")
            print(f"      应该是数组，但实际是标量")
            print(f"      这会导致 len() 错误")
        elif isinstance(ratings, np.ndarray):
            print(f"    ✓ 类型正确: numpy.ndarray")
            print(f"    形状: {ratings.shape}")
            print(f"    长度: {len(ratings)}")
            print(f"    数据类型: {ratings.dtype}")
            if len(ratings) > 0:
                print(f"    前5个值: {ratings[:5]}")
        else:
            print(f"    ⚠️  未知类型: {type(ratings)}")
            try:
                print(f"    尝试转换为数组...")
                ratings_arr = np.array(ratings)
                print(f"    转换后形状: {ratings_arr.shape}")
            except Exception as e:
                print(f"    ✗ 转换失败: {e}")
    
    # 模拟提取过程
    print("\n3. 模拟提取过程:")
    if len(ratings_list) >= 3:
        ratings_t_minus_2 = ratings_list[0]
        ratings_t_minus_1 = ratings_list[1]
        ratings_t = ratings_list[2]
        
        print(f"  ratings_t_minus_2类型: {type(ratings_t_minus_2)}")
        print(f"  ratings_t_minus_1类型: {type(ratings_t_minus_1)}")
        print(f"  ratings_t类型: {type(ratings_t)}")
        
        # 测试len()
        try:
            if ratings_t_minus_2 is not None:
                len_val = len(ratings_t_minus_2)
                print(f"  ✓ len(ratings_t_minus_2) = {len_val}")
            else:
                print(f"  - ratings_t_minus_2是None")
        except TypeError as e:
            print(f"  ❌ len(ratings_t_minus_2) 失败: {e}")
            print(f"     这就是Agent3报错的原因！")
            print(f"\n  修复建议:")
            print(f"    1. 检查prepare_temporal_data方法中提取评级数据的代码")
            print(f"    2. 确保返回的是数组而不是标量")
            print(f"    3. 在Agent3中添加类型检查")
    
    print("\n" + "=" * 80)
    print("诊断完成！")
    print("=" * 80)

if __name__ == "__main__":
    diagnose_ratings_format()
