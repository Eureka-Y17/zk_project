"""
从已有结果文件中提取并整理数据，生成"年份×攻击率×模型"的准确率表格

不需要运行实验，直接从已有文件中提取：
1. further_results.md - 包含完整的实验结果
2. psagnn_results.csv - 已有的 PSAGNN/SAGNN 结果
3. module4_results.csv - 模块四的结果
"""

import re
import pandas as pd
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
OUTPUT_DIR = RESULTS_DIR
OUTPUT_CSV = OUTPUT_DIR / "all_results_organized.csv"
SUMMARY_LONG = OUTPUT_DIR / "year_attack_summary_long.csv"
SUMMARY_WIDE = OUTPUT_DIR / "year_attack_summary_wide.csv"
# 论文 Fig.5 补充数据（PDF 中无数值表，可从图中读取后填入此文件）
PAPER_FIG5_SUPPLEMENT = RESULTS_DIR / "paper_fig5_supplement.csv"
# 宽表列顺序：含论文中的基线 RGCN, ProGNN, STABLE, GraphMAE, RTGCN, NoisyGNN
MODELS_ORDER_WIDE = [
    "GCN", "GAT", "TGAR", "HFTCRNet", "DPTAP",
    "RGCN", "ProGNN", "STABLE", "GraphMAE", "RTGCN", "NoisyGNN",
    "SAGNN", "PSAGNN", "Module4",
]


def extract_from_further_results() -> pd.DataFrame:
    """从 further_results.md 提取数据"""
    further_results = RESULTS_DIR / "further_results.md"
    if not further_results.exists():
        return pd.DataFrame()
    
    with open(further_results, 'r', encoding='utf-8') as f:
        content = f.read()
    
    rows = []
    
    # 1. 提取攻击下的结果（SAGNN, PSAGNN）
    # 表格格式: | PSAGNN-0.05 | 0.5167 | 0.5422 | 0.4672 | ... |
    attack_pattern = r'\|   Method    \|(.*?)\|\n\|.*?\|\n((?:\|.*?\|\n)+)'
    match = re.search(r'##### Accuracy.*?\n' + attack_pattern, content, re.DOTALL)
    
    if match:
        quarters_str = match.group(1)
        data_lines = match.group(2).strip().split('\n')
        
        # 解析季度列名
        quarters = []
        for q in quarters_str.split('|'):
            q = q.strip()
            if q and re.match(r'\d{4}Q\d', q):
                year = int(q[:4])
                quarter = int(q[5])
                quarters.append((year, quarter))
        
        # 解析数据行
        for line in data_lines:
            if not line.strip() or 'Method' in line or '---' in line:
                continue
            
            parts = [p.strip() for p in line.split('|') if p.strip()]
            if len(parts) < 2:
                continue
            
            method_str = parts[0]
            values = parts[1:]
            
            # 解析方法名和攻击率
            m = re.match(r'(\w+)-([\d.]+)', method_str)
            if not m:
                continue
            
            model = m.group(1)
            attack_rate = float(m.group(2))
            
            for i, (year, quarter) in enumerate(quarters):
                if i < len(values):
                    try:
                        acc = float(values[i])
                        rows.append({
                            'year': year,
                            'quarter': quarter,
                            'attack_rate': attack_rate,
                            'model': model,
                            'accuracy': acc
                        })
                    except ValueError:
                        pass
    
    # 2. 提取无攻击下的基线模型结果（季度数据）
    # 表格格式: |   GCN    | 0.4721 | 0.6053 | 0.5202 | ... |
    # 查找 "### Quarterly Credit Rating Results" 部分的 Accuracy 表格
    baseline_match = re.search(
        r'### Quarterly Credit Rating Results.*?\*\*Accuracy\*\*.*?\n\|  Method  \|(.*?)\|\n\|.*?\|\n((?:\|.*?\|\n)+)',
        content,
        re.DOTALL
    )
    
    if baseline_match:
        quarters_str = baseline_match.group(1)
        data_lines = baseline_match.group(2).strip().split('\n')
        
        # 解析季度
        quarters = []
        for q in quarters_str.split('|'):
            q = q.strip()
            if q and re.match(r'\d{4}Q\d', q):
                year = int(q[:4])
                quarter = int(q[5])
                quarters.append((year, quarter))
        
        # 解析数据行
        for line in data_lines:
            if not line.strip() or 'Method' in line or '---' in line or ':' in line:
                continue
            
            parts = [p.strip() for p in line.split('|') if p.strip()]
            if len(parts) < 2:
                continue
            
            model = parts[0]
            # 跳过空模型名
            if not model or model in ['Method', 'GCN', 'GAT', 'TGAR', 'HFTCRNet', 'DPTAP']:
                # 检查是否是模型行（第一个非空部分应该是模型名）
                if model in ['GCN', 'GAT', 'TGAR', 'HFTCRNet', 'DPTAP']:
                    values = parts[1:]
                    
                    for i, (year, quarter) in enumerate(quarters):
                        if i < len(values):
                            try:
                                acc = float(values[i])
                                rows.append({
                                    'year': year,
                                    'quarter': quarter,
                                    'attack_rate': 0.0,
                                    'model': model,
                                    'accuracy': acc
                                })
                            except ValueError:
                                pass
            else:
                # 如果第一个部分不是已知模型名，尝试解析
                values = parts[1:]
                if len(values) >= len(quarters):
                    for i, (year, quarter) in enumerate(quarters):
                        if i < len(values):
                            try:
                                acc = float(values[i])
                                rows.append({
                                    'year': year,
                                    'quarter': quarter,
                                    'attack_rate': 0.0,
                                    'model': model,
                                    'accuracy': acc
                                })
                            except ValueError:
                                pass
    
    return pd.DataFrame(rows)


def load_existing_csvs() -> pd.DataFrame:
    """从已有的 CSV 文件加载数据"""
    rows = []
    
    # 1. psagnn_results.csv
    psagnn_csv = RESULTS_DIR / "psagnn_results.csv"
    if psagnn_csv.exists():
        try:
            df = pd.read_csv(psagnn_csv)
            if 'year' in df.columns and 'quarter' in df.columns:
                for _, row in df.iterrows():
                    rows.append({
                        'year': int(row['year']),
                        'quarter': int(row['quarter']),
                        'attack_rate': float(row.get('attack_rate', 0.0)),
                        'model': str(row['model']),
                        'accuracy': float(row['accuracy'])
                    })
        except Exception as e:
            print(f"读取 psagnn_results.csv 时出错: {e}")
    
    # 2. module4_results.csv
    module4_csv = RESULTS_DIR / "module4_results.csv"
    if module4_csv.exists():
        try:
            df = pd.read_csv(module4_csv)
            if 'year' in df.columns and 'quarter' in df.columns:
                for _, row in df.iterrows():
                    rows.append({
                        'year': int(row['year']),
                        'quarter': int(row['quarter']),
                        'attack_rate': float(row.get('attack_rate', 0.0)),
                        'model': 'Module4',
                        'accuracy': float(row['accuracy'])
                    })
        except Exception as e:
            print(f"读取 module4_results.csv 时出错: {e}")
    
    # 3. fig5_results.csv（跑完 run_fig5_experiment.py 后会有，含 GCN/GAT/TGAR/SAGNN/PSAGNN 在各攻击率下的准确率）
    fig5_csv = RESULTS_DIR / "fig5_results.csv"
    if fig5_csv.exists():
        try:
            df = pd.read_csv(fig5_csv)
            if 'year' in df.columns and 'quarter' in df.columns and 'model' in df.columns and 'accuracy' in df.columns:
                for _, row in df.iterrows():
                    rows.append({
                        'year': int(row['year']),
                        'quarter': int(row['quarter']),
                        'attack_rate': float(row.get('attack_rate', 0.0)),
                        'model': str(row['model']),
                        'accuracy': float(row['accuracy'])
                    })
        except Exception as e:
            print(f"读取 fig5_results.csv 时出错: {e}")
    
    return pd.DataFrame(rows)


def load_paper_fig5_supplement() -> pd.DataFrame:
    """加载论文 Fig.5 补充数据（paper_fig5_supplement.csv），返回与 summary 同结构的 DataFrame。"""
    if not PAPER_FIG5_SUPPLEMENT.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(PAPER_FIG5_SUPPLEMENT)
        if "year" not in df.columns or "attack_rate" not in df.columns or "model" not in df.columns or "mean_accuracy" not in df.columns:
            return pd.DataFrame()
        out = df[["year", "attack_rate", "model", "mean_accuracy"]].copy()
        out["std_accuracy"] = 0.0
        out["n_quarters"] = 1
        return out
    except Exception as e:
        print(f"读取 paper_fig5_supplement.csv 时出错: {e}")
        return pd.DataFrame()


def organize_by_year_attack_model(df: pd.DataFrame) -> pd.DataFrame:
    """按年份、攻击率、模型汇总（计算季度平均值）"""
    summary_rows = []
    
    for year in sorted(df['year'].unique()):
        for attack_rate in sorted(df['attack_rate'].unique()):
            for model in sorted(df['model'].unique()):
                subset = df[
                    (df['year'] == year) &
                    (df['attack_rate'] == attack_rate) &
                    (df['model'] == model)
                ]
                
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
    
    return pd.DataFrame(summary_rows)


def create_wide_table(summary_df: pd.DataFrame) -> str:
    """创建宽表格式（适合论文表格），列顺序含论文基线，缺值填 -"""
    output_lines = []
    output_lines.append("# 各年份、各攻击率下各模型的平均准确率汇总表\n")
    output_lines.append("说明：表中数值为各年份4个季度的平均准确率；论文 Fig.5 基线(RGCN/ProGNN/STABLE/GraphMAE/RTGCN/NoisyGNN)可填入 results/paper_fig5_supplement.csv 后重新运行本脚本合并。\n\n")
    
    for attack_rate in sorted(summary_df["attack_rate"].unique()):
        output_lines.append(f"## 攻击率: {attack_rate}\n")
        
        sub_df = summary_df[summary_df["attack_rate"] == attack_rate]
        pivot = sub_df.pivot_table(
            index="year",
            columns="model",
            values="mean_accuracy",
            aggfunc="first",
        )
        # 按固定列顺序输出，缺失列用 NaN 再转为 -
        pivot = pivot.reindex(columns=MODELS_ORDER_WIDE)
        
        output_lines.append("年份," + ",".join(MODELS_ORDER_WIDE) + "\n")
        # 仅输出 2019–2023，与 year_attack_summary_wide 保持一致（不含 2018）
        years_to_show = [y for y in sorted(pivot.index) if 2019 <= y <= 2023]
        for year in years_to_show:
            row = [str(year)]
            for col in MODELS_ORDER_WIDE:
                val = pivot.loc[year, col]
                if pd.notna(val):
                    # 统一保留 3 位小数，便于阅读和排版
                    row.append(f"{val:.3f}")
                else:
                    row.append("-")
            output_lines.append(",".join(row) + "\n")
        
        output_lines.append("\n")
    
    return "".join(output_lines)


def main():
    """主函数"""
    print("=" * 60)
    print("从已有结果文件中提取并整理数据")
    print("=" * 60)
    
    # 1. 从 further_results.md 提取
    print("\n1. 从 further_results.md 提取数据...")
    df1 = extract_from_further_results()
    print(f"   提取到 {len(df1)} 条记录")
    
    # 2. 从已有 CSV 加载
    print("\n2. 从已有 CSV 文件加载数据...")
    df2 = load_existing_csvs()
    print(f"   加载到 {len(df2)} 条记录")
    
    # 3. 合并数据
    print("\n3. 合并数据...")
    df_all = pd.concat([df1, df2], ignore_index=True)
    df_all = df_all.drop_duplicates(
        subset=['year', 'quarter', 'attack_rate', 'model'],
        keep='last'
    )
    print(f"   合并后共 {len(df_all)} 条记录")
    
    if df_all.empty:
        print("\n错误: 没有提取到任何数据！")
        return
    
    # 显示统计信息
    print(f"\n数据统计:")
    print(f"  年份范围: {df_all['year'].min()} - {df_all['year'].max()}")
    print(f"  模型: {', '.join(sorted(df_all['model'].unique()))}")
    print(f"  攻击率: {', '.join([f'{x:.2f}' for x in sorted(df_all['attack_rate'].unique())])}")
    
    # 4. 保存原始数据
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(OUTPUT_CSV, index=False, encoding='utf-8')
    print(f"\n4. 已保存原始数据到: {OUTPUT_CSV}")
    
    # 5. 按年份、攻击率、模型汇总
    print("\n5. 按年份、攻击率、模型汇总...")
    summary_df = organize_by_year_attack_model(df_all)
    # 合并论文 Fig.5 补充数据（paper_fig5_supplement.csv），仅填充我们尚无的 (年, 攻击率, 模型)
    supplement = load_paper_fig5_supplement()
    if not supplement.empty:
        before = len(summary_df)
        summary_df = pd.concat([summary_df, supplement], ignore_index=True)
        summary_df = summary_df.drop_duplicates(subset=["year", "attack_rate", "model"], keep="first")
        added = len(summary_df) - before
        if added > 0:
            print(f"   已合并 paper_fig5_supplement.csv 中 {added} 条补充数据")
    summary_df.to_csv(SUMMARY_LONG, index=False, encoding='utf-8')
    print(f"   已保存汇总结果（长表）到: {SUMMARY_LONG}")
    
    # 6. 生成宽表
    print("\n6. 生成宽表格式...")
    wide_table = create_wide_table(summary_df)
    try:
        with open(SUMMARY_WIDE, 'w', encoding='utf-8') as f:
            f.write(wide_table)
        print(f"   已保存汇总结果（宽表）到: {SUMMARY_WIDE}")
    except PermissionError:
        fallback = OUTPUT_DIR / "year_attack_summary_wide_new.csv"
        with open(fallback, 'w', encoding='utf-8') as f:
            f.write(wide_table)
        print(f"   原文件被占用，已保存到: {fallback}（请关闭 Excel 后将该文件重命名替换原宽表）")
    
    # 7. 显示预览
    print("\n" + "=" * 60)
    print("预览：各年份、各攻击率下各模型的平均准确率")
    print("=" * 60)
    for attack_rate in sorted(summary_df['attack_rate'].unique()):
        print(f"\n攻击率: {attack_rate}")
        sub_df = summary_df[summary_df['attack_rate'] == attack_rate]
        pivot = sub_df.pivot_table(
            index='year',
            columns='model',
            values='mean_accuracy',
            aggfunc='first'
        )
        print(pivot.to_string(float_format='%.4f'))
    
    # 8. 生成按季度细分的详细表（对应 Fig.5 季度粒度）
    print("\n8. 生成按季度细分的详细表...")
    try:
        import build_quarterly_detail
        build_quarterly_detail.main()
    except Exception as e:
        print(f"   生成季度表时出错（可稍后单独运行 build_quarterly_detail.py）: {e}")

    print("\n" + "=" * 60)
    print("完成！")
    print("=" * 60)
    print(f"\n生成的文件:")
    print(f"  1. {OUTPUT_CSV} - 原始详细数据（年份×季度×攻击率×模型）")
    print(f"  2. {SUMMARY_LONG} - 汇总长表（年份×攻击率×模型，含平均值和标准差）")
    print(f"  3. {SUMMARY_WIDE} - 汇总宽表（适合直接用于论文表格）")
    print(f"  4. year_quarter_attack_detail.csv - 按年、季度、攻击率、模型的准确率（长表）")
    print(f"  5. year_quarter_attack_wide.csv - 按年、季度、攻击率细分的宽表")


if __name__ == "__main__":
    main()
