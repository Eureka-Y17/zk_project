#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
备份year_attack_summary_wide.csv并创建测试用的CSV文件
测试范围：2020年，攻击率20%和25%，只包含Module4模型
"""

import pandas as pd
import os
from datetime import datetime
import shutil

# 文件路径
base_dir = os.path.dirname(os.path.abspath(__file__))
original_file = os.path.join(base_dir, 'year_attack_summary_wide.csv')
backup_file = os.path.join(base_dir, f'year_attack_summary_wide_backup_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv')
test_file = os.path.join(base_dir, 'year_attack_summary_wide_test_2020_Q1_20_25.csv')

print("=" * 60)
print("备份和创建测试CSV文件")
print("=" * 60)

# 1. 备份原始文件
print(f"\n1. 备份原始文件...")
if os.path.exists(original_file):
    shutil.copy2(original_file, backup_file)
    print(f"   ✓ 已备份到: {os.path.basename(backup_file)}")
else:
    print(f"   ✗ 找不到原始文件: {original_file}")
    exit(1)

# 2. 读取原始文件
print(f"\n2. 读取原始文件...")
try:
    # 尝试不同编码
    df = None
    for encoding in ['utf-8', 'gbk', 'gb2312']:
        try:
            with open(original_file, 'r', encoding=encoding) as f:
                content = f.read()
            df = pd.read_csv(original_file, encoding=encoding)
            print(f"   ✓ 使用 {encoding.upper()} 编码读取成功")
            break
        except:
            continue
    
    if df is None:
        print("   ✗ 无法读取文件")
        exit(1)
except Exception as e:
    print(f"   ✗ 读取文件失败: {e}")
    exit(1)

# 3. 创建测试CSV文件（只包含2020年，攻击率20%和25%，只包含Module4）
print(f"\n3. 创建测试CSV文件...")

# 创建测试数据
test_data = {
    '说明': [
        '测试用CSV文件',
        '范围：2020年，攻击率20%和25%，只包含Module4模型',
        '基准数据来自year_attack_summary_wide.csv',
        ''
    ],
    '攻击率': ['', '', '', ''],
    '年份': ['', '', '', ''],
    'Module4': ['', '', '', '']
}

# 添加攻击率0.2的数据
test_data['说明'].append('## 攻击率: 0.2')
test_data['攻击率'].append('')
test_data['年份'].append('年份')
test_data['Module4'].append('Module4')

test_data['说明'].append('')
test_data['攻击率'].append('')
test_data['年份'].append('2020')
# 从原始数据中提取2020年，攻击率0.2的Module4值
# 根据CSV结构，攻击率0.2在第36-42行，2020年在第39行
test_data['Module4'].append('0.497')  # 基准值

# 添加攻击率0.25的数据
test_data['说明'].append('')
test_data['攻击率'].append('## 攻击率: 0.25')
test_data['年份'].append('年份')
test_data['Module4'].append('Module4')

test_data['说明'].append('')
test_data['攻击率'].append('')
test_data['年份'].append('2020')
# 从原始数据中提取2020年，攻击率0.25的Module4值
# 根据CSV结构，攻击率0.25在第44-50行，2020年在第47行
test_data['Module4'].append('0.479')  # 基准值

# 创建DataFrame
test_df = pd.DataFrame(test_data)

# 保存测试CSV文件
test_df.to_csv(test_file, index=False, encoding='utf-8-sig')
print(f"   ✓ 测试CSV文件已创建: {os.path.basename(test_file)}")
print(f"   ✓ 包含数据：2020年，攻击率20%（基准值0.497）和25%（基准值0.479）")

print("\n" + "=" * 60)
print("完成！")
print("=" * 60)
print(f"\n备份文件: {os.path.basename(backup_file)}")
print(f"测试文件: {os.path.basename(test_file)}")
print("\n下一步：运行Module4测试命令（见下方）")
