"""
从 further_results.md 中提取实验结果并整理成 CSV 表格

不需要运行实验，直接从已有的 markdown 文件中提取数据。
"""

import re
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
FURTHER_RESULTS = RESULTS_DIR / "further_results.md"
OUTPUT_CSV = RESULTS_DIR / "extracted_results.csv"
SUMMARY_LONG = RESULTS_DIR / "year_attack_summary_long.csv"
SUMMARY_WIDE = RESULTS_DIR / "year_attack_summary_wide.csv"


def parse_markdown_table(content: str) -> pd.DataFrame:
    """解析 markdown 表格，提取年份、季度、攻击率、模型、准确率"""
    rows = []
    
    # 解析攻击下的结果表格
    # 格式: | PSAGNN-0.05 | 0.5167 | 0.5422 | ... |
    # 列名: |   Method    | 2023Q1 | 2022Q4 | ... |
    
    # 找到 "### Quarterly Credit Rating Results under Attack" 部分
    attack_section = re.search(
        r'### Quarterly Credit Rating Results under Attack.*?##### Accuracy(.*?)(?=##### Macro|\Z)',
        content,
        re.DOTALL
    )
    
    if attack_section:
        table_text = attack_section.group(1)
        lines = [line.strip() for line in table_text.split('\n') if line.strip() and '|' in line]
        
        if len(lines) >= 2:
            # 第一行是表头，第二行是分隔符，从第三行开始是数据
            header_line = lines[0]
            data_lines = lines[2:]  # 跳过表头和分隔符
            
            # 解析表头，提取年份和季度
            header_parts = [p.strip() for p in header_line.split('|') if p.strip()]
            quarters = header_parts[1:]  # 跳过 "Method" 列
            
            # 解析数据行
            for line in data_lines:
                parts = [p.strip() for p in line.split('|') if p.strip()]
                if len(parts) < 2:
                    continue
                
                method_str = parts[0]  # 如 "PSAGNN-0.05"
                values = parts[1:]  # 准确率值
                
                # 解析方法名和攻击率
                match = re.match(r'(\w+)-([\d.]+)', method_str)
                if not match:
                    continue
                
                model = match.group(1)  # PSAGNN 或 SAGNN
                attack_rate = float(match.group(2))  # 0.05, 0.10, 0.15, 0.20, 0.25
                
                # 解析每个季度的值
                for i, quarter_str in enumerate(quarters):
                    if i >= len(values):
                        break
                    
                    try:
                        year = int(quarter_str[:4])  # 2023
                        quarter = int(quarter_str[5])  # Q1 -> 1
                        accuracy = float(values[i])
                        
                        rows.append({
                            'year': year,
                            'quarter': quarter,
                            'attack_rate': attack_rate,
                            'model': model,
                            'accuracy': accuracy
                        })
                    except (ValueError, IndexError):
                        continue
    
    # 解析无攻击下的基线模型结果
    # 格式: |   GCN    | 0.4721 | 0.6384 | ... |
    baseline_section = re.search(
        r'\*\*准确率\*\*.*?\| Method.*?\|(.*?)(?=\*\*宏平均|\Z)',
        content,
        re.DOTALL
    )
    
    if baseline_section:
        table_text = baseline_section.group(1)
        lines = [line.strip() for line in table_text.split('\n') if line.strip() and '|' in line]
        
        if len(lines) >= 2:
            header_line = lines[0]
            data_lines = lines[2:]
            
            # 解析表头（年份）
            header_parts = [p.strip() for p in header_line.split('|') if p.strip()]
            years = [int(y) for y in header_parts[1:] if y.isdigit()]  # 2023, 2022, ...
            
            # 解析数据行
            for line in data_lines:
                parts = [p.strip() for p in line.split('|') if p.strip()]
                if len(parts) < 2:
                    continue
                
                model = parts[0]  # GCN, GAT, TGAR, HFTCRNet, DPTAP
                values = parts[1:]
                
                # 对于每个年份，需要计算该年份所有季度的平均值
                # 但表格只给出了年度平均值，我们需要按季度分配
                # 这里假设每个季度的值相同（或者我们可以从其他数据推断）
                # 实际上，further_results.md 中有季度数据，让我们解析那个
                pass
    
    # 解析季度详细结果（无攻击）
    quarterly_section = re.search(
        r'### Quarterly Credit Rating Results.*?\*\*Accuracy\*\*(.*?)(?=##### Macro|\Z)',
        content,
        re.DOTALL
    )
    
    if quarterly_section:
        table_text = quarterly_section.group(1)
        lines = [line.strip() for line in table_text.split('\n') if line.strip() and '|' in line]
        
        if len(lines) >= 2:
            header_line = lines[0]
            data_lines = lines[2:]
            
            header_parts = [p.strip() for p in header_line.split('|') if p.strip()]
            quarters = header_parts[1:]  # 2023Q1, 2022Q4, ...
            
            for line in data_lines:
                parts = [p.strip() for p in line.split('|') if p.strip()]
                if len(parts) < 2:
                    continue
                
                model = parts[0]  # GCN, GAT, TGAR, HFTCRNet, DPTAP
                values = parts[1:]
                
                for i, quarter_str in enumerate(quarters):
                    if i >= len(values):
                        break
                    
                    try:
                        year = int(quarter_str[:4])
                        quarter = int(quarter_str[5])
                        accuracy = float(values[i])
                        
                        rows.append({
                            'year': year,
                            'quarter': quarter,
                            'attack_rate': 0.0,  # 无攻击
                            'model': model,
                            'accuracy': accuracy
                        })
                    except (ValueError, IndexError):
                        continue
    
    return pd.DataFrame(rows)


def main():
    """主函数：提取数据并整理"""
    print("正在从 further_results.md 提取数据...")
    
    if not FURTHER_RESULTS.exists():
        print(f"错误: 未找到文件 {FURTHER_RESULTS}")
        return
    
    with open(FURTHER_RESULTS, 'r', encoding='utf-8') as f:
        content = f.read()
    
    df = parse_markdown_table(content)
    
    if df.empty:
        print("警告: 未能提取到任何数据")
        return
    
    print(f"提取到 {len(df)} 条记录")
    print(f"年份范围: {df['year'].min()} - {df['year'].max()}")
    print(f"模型: {sorted(df['model'].unique())}")
    print(f"攻击率: {sorted(df['attack_rate'].unique())}")
    
    # 保存原始提取结果
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8')
    print(f"\n已保存原始结果到: {OUTPUT_CSV}")
    
    # 按年份和攻击率汇总（计算每个年份4个季度的平均值）
    summary_rows = []
    for year in sorted(df['year'].unique()):
        for attack_rate in sorted(df['attack_rate'].unique()):
            for model in sorted(df['model'].unique()):
                subset = df[(df['year'] == year) & 
                            (df['attack_rate'] == attack_rate) & 
                            (df['model'] == model)]
                
                if len(subset) > 0:
                    mean_acc = subset['accuracy'].mean()
                    std_acc = subset['accuracy'].std() if len(subset) > 1 else 0.0
                    n_quarters = len(subset)
                    
                    summary_rows.append({
                        'year': year,
                        'attack_rate': attack_rate,
                        'model': model,
                        'mean_accuracy': round(mean_acc, 6),
                        'std_accuracy': round(std_acc, 6),
                        'n_quarters': n_quarters
                    })
    
    summary_df = pd.DataFrame(summary_rows)
    
    # 保存长表格式
    summary_df.to_csv(SUMMARY_LONG, index=False, encoding='utf-8')
    print(f"已保存汇总结果（长表）到: {SUMMARY_LONG}")
    
    # 生成宽表格式（按攻击率分组）
    with open(SUMMARY_WIDE, 'w', encoding='utf-8') as f:
        f.write("# 各年份、各攻击率下各模型的平均准确率汇总表\n\n")
        
        for attack_rate in sorted(summary_df['attack_rate'].unique()):
            f.write(f"## 攻击率: {attack_rate}\n\n")
            
            sub_df = summary_df[summary_df['attack_rate'] == attack_rate]
            pivot = sub_df.pivot_table(
                index='year',
                columns='model',
                values='mean_accuracy',
                aggfunc='first'
            )
            
            # 确保列顺序
            models_order = ['GCN', 'GAT', 'TGAR', 'HFTCRNet', 'DPTAP', 'SAGNN', 'PSAGNN', 'Module4']
            existing_models = [m for m in models_order if m in pivot.columns]
            pivot = pivot[existing_models]
            
            pivot.to_csv(f, float_format='%.6f')
            f.write("\n\n")
    
    print(f"已保存汇总结果（宽表）到: {SUMMARY_WIDE}")
    print("\n完成！")


if __name__ == "__main__":
    main()
