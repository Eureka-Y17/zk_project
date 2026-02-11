import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib import rcParams

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 获取脚本所在目录
try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    # 如果__file__不存在，使用当前工作目录
    script_dir = os.getcwd()

csv_file = os.path.join(script_dir, 'year_attack_summary_wide.csv')

# 如果文件不存在，尝试在工作区根目录查找
if not os.path.exists(csv_file):
    # 尝试向上查找
    current = script_dir
    for _ in range(5):  # 最多向上查找5层
        parent = os.path.dirname(current)
        test_path = os.path.join(parent, 'interbank-main', 'interbank-main', 'results', 'year_attack_summary_wide.csv')
        if os.path.exists(test_path):
            csv_file = test_path
            script_dir = os.path.dirname(test_path)
            break
        if parent == current:
            break
        current = parent

print(f"使用CSV文件: {csv_file}")

# 读取CSV文件，尝试不同的编码
try:
    df = pd.read_csv(csv_file, header=None, encoding='utf-8')
except UnicodeDecodeError:
    try:
        df = pd.read_csv(csv_file, header=None, encoding='gbk')
    except UnicodeDecodeError:
        df = pd.read_csv(csv_file, header=None, encoding='gb2312')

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
def parse_data():
    data = {}
    current_attack_rate = None
    header_row = None
    data_rows = []
    
    for idx, row in df.iterrows():
        first_col = str(row[0]).strip() if pd.notna(row[0]) else ""
        
        if '攻击率' in first_col:
            # 保存之前的数据
            if current_attack_rate is not None and header_row is not None and data_rows:
                data[current_attack_rate] = pd.DataFrame(data_rows, columns=header_row)
            # 开始新的攻击率
            current_attack_rate = float(first_col.split()[-1])
            header_row = None
            data_rows = []
        elif first_col == '年份':
            # 这是表头行
            header_row = [str(x).strip() for x in row.tolist() if pd.notna(x) and str(x).strip()]
        elif first_col and first_col.isdigit():
            # 这是数据行（年份）
            data_rows.append([str(x).strip() if pd.notna(x) else '' for x in row.tolist()])
    
    # 保存最后一个攻击率的数据
    if current_attack_rate is not None and header_row is not None and data_rows:
        data[current_attack_rate] = pd.DataFrame(data_rows, columns=header_row)
    
    return data

# 解析数据
parsed_data = parse_data()

# 创建图形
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
        for alg in algorithms:
            if alg in data_df.columns:
                # 提取年份和准确率数据
                year_data = []
                acc_data = []
                
                for year in years:
                    year_str = str(year)
                    # 查找匹配的年份行
                    matching_rows = data_df[data_df['年份'].astype(str).str.strip() == year_str]
                    if not matching_rows.empty:
                        value = matching_rows[alg].values[0]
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
output_file = os.path.join(script_dir, 'performance_comparison.png')
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"图片已保存为 {output_file}")

# 显示图片
plt.show()
