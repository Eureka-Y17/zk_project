#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
保存当前 year_attack_summary_wide.csv 为基准文件（只测 Module4 时用此基准对比）。
- 复制为 year_attack_summary_wide_baseline.csv（固定文件名，便于对比）
- 同时生成带时间戳的备份 year_attack_summary_wide_backup_YYYYMMDD_HHMMSS.csv
"""

import os
import shutil
from datetime import datetime

base_dir = os.path.dirname(os.path.abspath(__file__))
original = os.path.join(base_dir, 'year_attack_summary_wide.csv')
baseline = os.path.join(base_dir, 'year_attack_summary_wide_baseline.csv')
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
backup = os.path.join(base_dir, f'year_attack_summary_wide_backup_{timestamp}.csv')

print("=" * 60)
print("保存基准 CSV（用于只测 Module4 时对比）")
print("=" * 60)

if not os.path.exists(original):
    print(f"错误：找不到 {original}")
    exit(1)

# 1. 固定名称的基准文件（覆盖旧基准）
shutil.copy2(original, baseline)
print(f"\n[1] 已保存基准文件: year_attack_summary_wide_baseline.csv")

# 2. 带时间戳的备份（保留历史）
shutil.copy2(original, backup)
print(f"[2] 已备份: year_attack_summary_wide_backup_{timestamp}.csv")

print("\n基准文件用途：只跑 Module4 时，用当前结果与 baseline 中 Module4 列对比。")
print("2020 年参考：攻击率 20% → 0.497，攻击率 25% → 0.479")
print("=" * 60)
