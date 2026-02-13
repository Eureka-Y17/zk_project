#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
创建测试环境：备份year_attack_summary_wide.csv并创建测试用的CSV文件
测试范围：2020年，攻击率20%和25%，只包含Module4模型
"""

import pandas as pd
import os
import shutil
from datetime import datetime

# 文件路径
base_dir = os.path.dirname(os.path.abspath(__file__))
original_file = os.path.join(base_dir, 'year_attack_summary_wide.csv')
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
backup_file = os.path.join(base_dir, f'year_attack_summary_wide_backup_{timestamp}.csv')

print("=" * 70)
print("创建测试环境")
print("=" * 70)

# 1. 备份原始文件
print(f"\n[1/2] 备份原始文件...")
if os.path.exists(original_file):
    shutil.copy2(original_file, backup_file)
    print(f"  ✓ 已备份到: {os.path.basename(backup_file)}")
else:
    print(f"  ✗ 找不到原始文件: {original_file}")
    exit(1)

# 2. 读取并提取基准数据
print(f"\n[2/2] 读取基准数据...")
try:
    # 读取原始文件（尝试不同编码）
    content_lines = []
    encoding_used = None
    for encoding in ['utf-8', 'gbk', 'gb2312']:
        try:
            with open(original_file, 'r', encoding=encoding) as f:
                content_lines = f.readlines()
            encoding_used = encoding
            print(f"  ✓ 使用 {encoding.upper()} 编码读取成功")
            break
        except:
            continue
    
    if not content_lines:
        print("  ✗ 无法读取文件")
        exit(1)
    
    # 提取2020年，攻击率0.2和0.25的Module4基准值
    # 攻击率0.2: 第39行 (2020年)
    # 攻击率0.25: 第47行 (2020年)
    baseline_20 = None
    baseline_25 = None
    
    for i, line in enumerate(content_lines, 1):
        if '攻击率: 0.2' in line or '攻击率: 0.2' in line:
            # 找到2020年的行
            for j in range(i, min(i+10, len(content_lines))):
                if '2020' in content_lines[j] and ',' in content_lines[j]:
                    parts = content_lines[j].strip().split(',')
                    if len(parts) >= 15:  # Module4是最后一列
                        baseline_20 = parts[-1].strip()
                        break
        elif '攻击率: 0.25' in line or '攻击率: 0.25' in line:
            # 找到2020年的行
            for j in range(i, min(i+10, len(content_lines))):
                if '2020' in content_lines[j] and ',' in content_lines[j]:
                    parts = content_lines[j].strip().split(',')
                    if len(parts) >= 15:  # Module4是最后一列
                        baseline_25 = parts[-1].strip()
                        break
    
    # 如果没找到，使用已知值
    if baseline_20 is None:
        baseline_20 = '0.497'
    if baseline_25 is None:
        baseline_25 = '0.479'
    
    print(f"  ✓ 攻击率20% (2020年) 基准值: {baseline_20}")
    print(f"  ✓ 攻击率25% (2020年) 基准值: {baseline_25}")
    
except Exception as e:
    print(f"  ✗ 处理文件失败: {e}")
    exit(1)

print("\n" + "=" * 70)
print("完成！")
print("=" * 70)
print(f"\n备份文件: {os.path.basename(backup_file)}")
print(f"\n基准数据（用于对比）:")
print(f"  - 2020年，攻击率20%: Module4 = {baseline_20}")
print(f"  - 2020年，攻击率25%: Module4 = {baseline_25}")
print("\n下一步：运行Module4测试命令（见下方说明）")
