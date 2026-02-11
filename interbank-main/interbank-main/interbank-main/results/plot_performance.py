#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成性能比较折线图
从year_attack_summary_wide.csv文件读取数据，生成6张折线图（对应6个攻击率）
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import sys

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 查找CSV文件
def find_csv_file():
    """查找CSV文件"""
    # 首先尝试脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_file = os.path.join(script_dir, 'year_attack_summary_wide.csv')
    
    if os.path.exists(csv_file):
        return csv_file, script_dir
    
    # 尝试当前工作目录
    csv_file = os.path.join(os.getcwd(), 'year_attack_summary_wide.csv')
    if os.path.exists(csv_file):
        return csv_file, os.getcwd()
    
    # 尝试相对路径
    csv_file = 'year_attack_summary_wide.csv'
    if os.path.exists(csv_file):
        return csv_file, os.getcwd()
    
    raise FileNotFoundError("找不到year_attack_summary_wide.csv文件")

# 查找CSV文件
try:
    csv_file, output_dir = find_csv_file()
    print(f"找到CSV文件: {csv_file}")
    print(f"输出目录: {output_dir}")
except FileNotFoundError as e:
    print(f"错误: {e}")
    print("请确保year_attack_summary_wide.csv文件在脚本同一目录下")
    sys.exit(1)

# 读取CSV文件，尝试不同的编码（优先GBK，因为文件可能是GBK编码）
print("正在读取CSV文件...")
df = None
for encoding in ['gbk', 'gb2312', 'utf-8', 'utf-8-sig']:
    try:
        df = pd.read_csv(csv_file, header=None, encoding=encoding)
        print(f"使用{encoding.upper()}编码读取成功")
        break
    except (UnicodeDecodeError, UnicodeError):
        continue
    except Exception as e:
        print(f"尝试{encoding}编码时出错: {e}")
        continue

if df is None:
    print("无法读取文件，尝试了多种编码都失败")
    sys.exit(1)

# 解析数据
attack_rates = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]
algorithms = ['GCN', 'GAT', 'TGAR', 'SAGNN', 'PSAGNN', 'Module4']
years = [2019, 2020, 2021, 2022, 2023]

# 定义颜色和标记样式（参考performance.png的样式）
colors = {
    'GCN': '#000000',      # 黑色
    'GAT': '#1f77b4',      # 蓝色
    'TGAR': '#9467bd',     # 紫色
    'SAGNN': '#2ca02c',    # 绿色
    'PSAGNN': '#d62728',   # 红色
    'Module4': '#ff7f0e'   # 橙色
}

markers = {
    'GCN': 'o',            # 圆圈
    'GAT': 'o',            # 圆圈
    'TGAR': 's',           # 方形
    'SAGNN': 'D',          # 菱形
    'PSAGNN': 'D',         # 菱形
    'Module4': '^'         # 三角形
}

# 解析CSV数据
print("正在解析数据...")
def parse_data():
    import re
    data = {}
    current_attack_rate = None
    header_row = None
    data_rows = []
    
    for idx, row in df.iterrows():
        first_col = str(row[0]).strip() if pd.notna(row[0]) else ""
        
        # 跳过空行
        if not first_col or first_col.lower() == 'nan':
            continue
        
        # 方法1: 尝试匹配攻击率行 - 查找包含已知攻击率数字的行
        attack_rate_match = None
        numbers = re.findall(r'\d+\.?\d*', first_col)
        
        if numbers:
            # 检查是否匹配已知的攻击率值
            for num_str in numbers:
                try:
                    val = float(num_str)
                    # 如果这个值在已知的攻击率列表中，且第一列包含这个数字
                    if val in attack_rates:
                        # 进一步确认：这个数字应该是攻击率（通常在行首或行中）
                        # 如果第一列主要是乱码+数字，很可能是攻击率行
                        if len(first_col) < 20:  # 攻击率行通常较短
                            attack_rate_match = val
                            break
                except:
                    pass
        
        if attack_rate_match is not None:
            # 保存之前的数据
            if current_attack_rate is not None and header_row is not None and data_rows:
                data[current_attack_rate] = pd.DataFrame(data_rows, columns=header_row)
            # 开始新的攻击率
            current_attack_rate = attack_rate_match
            header_row = None
            data_rows = []
        # 方法2: 识别表头行 - 第二列是GCN（算法名）
        elif len(row) > 1 and pd.notna(row[1]) and str(row[1]).strip() == 'GCN':
            # 这是表头行
            header_row = [str(x).strip() if pd.notna(x) and str(x).strip() else '' for x in row.tolist()]
            # 过滤掉空字符串，但保留所有列
            header_row = [x if x else f'col_{i}' for i, x in enumerate(header_row)]
        # 方法3: 识别数据行 - 第一列是4位数字年份
        elif first_col.isdigit() and len(first_col) == 4:
            year_val = int(first_col)
            if 2019 <= year_val <= 2023:  # 确认是有效年份
                # 这是数据行（年份）
                data_rows.append([str(x).strip() if pd.notna(x) else '' for x in row.tolist()])
    
    # 保存最后一个攻击率的数据
    if current_attack_rate is not None and header_row is not None and data_rows:
        data[current_attack_rate] = pd.DataFrame(data_rows, columns=header_row)
    
    return data

# 解析数据
parsed_data = parse_data()
print(f"成功解析 {len(parsed_data)} 个攻击率的数据")
if len(parsed_data) == 0:
    print("警告：未能解析任何数据！")
    print("前10行数据预览：")
    for i in range(min(10, len(df))):
        print(f"第{i}行: {df.iloc[i, 0]}")
    print("\n尝试调试：检查第一列的前几行...")

# 创建图形
print("正在生成图表...")
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('不同攻击率下的算法性能比较', fontsize=16, y=0.995)

# 扁平化axes数组以便遍历
axes_flat = axes.flatten()

# 为每个攻击率创建子图
for idx, attack_rate in enumerate(attack_rates):
    ax = axes_flat[idx]
    
    # 获取当前攻击率的数据
    if attack_rate in parsed_data:
        data_df = parsed_data[attack_rate]
        
        # 绘制每个算法的折线
        # 第一列是年份列（索引0）
        year_col_idx = 0
        
        for alg in algorithms:
            # 查找算法所在的列索引
            alg_col_idx = None
            for col_idx, col_name in enumerate(data_df.columns):
                if str(col_name).strip() == alg:
                    alg_col_idx = col_idx
                    break
            
            if alg_col_idx is not None:
                # 提取年份和准确率数据
                year_data = []
                acc_data = []
                
                for year in years:
                    year_str = str(year)
                    # 查找匹配的年份行（使用列索引）
                    matching_rows = data_df[data_df.iloc[:, year_col_idx].astype(str).str.strip() == year_str]
                    if not matching_rows.empty:
                        value = matching_rows.iloc[0, alg_col_idx]
                        # 处理缺失值（"-"或NaN）
                        if pd.notna(value):
                            value_str = str(value).strip()
                            if value_str != '-' and value_str != '' and value_str != 'nan':
                                try:
                                    acc_value = float(value_str)
                                    year_data.append(year)
                                    acc_data.append(acc_value * 100)  # 转换为百分比
                                except (ValueError, TypeError):
                                    pass
                
                if year_data and acc_data:
                    ax.plot(year_data, acc_data, 
                           color=colors[alg], 
                           marker=markers[alg],
                           label=alg,
                           linewidth=2,
                           markersize=8)
    
    # 设置子图标题
    ax.set_title(f'({chr(97+idx)}) Attack Rate: {int(attack_rate*100)}%', fontsize=12, pad=10)
    
    # 设置坐标轴
    ax.set_xlabel('年份', fontsize=10)
    ax.set_ylabel('准确率 (%)', fontsize=10)
    ax.set_xlim(2018.5, 2023.5)
    ax.set_ylim(20, 80)
    ax.set_xticks(years)
    ax.set_yticks([20, 40, 60, 80])
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

# 创建共享图例
fig.legend(algorithms, 
          loc='upper center', 
          ncol=6, 
          bbox_to_anchor=(0.5, 0.98),
          frameon=True,
          fontsize=10)

# 调整布局
plt.tight_layout(rect=[0, 0, 1, 0.96])

# 保存图片
output_file = os.path.join(output_dir, 'performance_comparison.png')
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"图片已保存为: {output_file}")

# 不显示图片（避免阻塞），图片已保存
# 如果需要查看图片，请打开保存的PNG文件
print("提示：图片已保存，可以直接打开查看")

print("完成！")
