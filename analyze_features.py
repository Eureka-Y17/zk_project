import pandas as pd
import numpy as np

# 读取数据
df = pd.read_csv('interbank-main/interbank-main/datasets/nodes/2020Q1.csv')

# 获取特征列（排除index和最后3列：rank_next_quarter, srisk_ratio, srisk_value）
features = df.iloc[:, 1:-3]
print(f"特征总数: {features.shape[1]}")
print(f"特征名称:\n{list(features.columns)}\n")

# 计算相关系数矩阵
corr_matrix = features.corr()

# 找出高相关性的特征对（|r| > 0.8）
high_corr_pairs = []
for i in range(len(corr_matrix.columns)):
    for j in range(i+1, len(corr_matrix.columns)):
        if abs(corr_matrix.iloc[i, j]) > 0.8:
            high_corr_pairs.append({
                'feature1': corr_matrix.columns[i],
                'feature2': corr_matrix.columns[j],
                'correlation': corr_matrix.iloc[i, j]
            })

print(f"高相关特征对数量（|r|>0.8）: {len(high_corr_pairs)}\n")

# 按相关系数绝对值排序
high_corr_pairs.sort(key=lambda x: abs(x['correlation']), reverse=True)

print("前30个最高相关的特征对:")
print("="*80)
for i, pair in enumerate(high_corr_pairs[:30], 1):
    print(f"{i:2d}. {pair['feature1'][:50]:50s} <-> {pair['feature2'][:50]:50s}")
    print(f"    相关系数: {pair['correlation']:.4f}\n")

# 识别特征组（基于高相关性聚类）
print("\n" + "="*80)
print("多重共线特征组分析:")
print("="*80)

# 资产负债组
asset_liability = ['Total_assets', 'Total_liabilities', 'Equity']
print("\n【资产负债组】")
for f1 in asset_liability:
    for f2 in asset_liability:
        if f1 != f2:
            if f1 in corr_matrix.columns and f2 in corr_matrix.columns:
                print(f"  {f1} <-> {f2}: {corr_matrix.loc[f1, f2]:.4f}")

# 资本充足率组
capital_group = ['Total_Capital', 'Tier_1_Capital', 'Tier_1_Ratio', 'Total_capital_adequacy_ratio', 'Unadjusted_leverage_ratio']
capital_exists = [f for f in capital_group if f in corr_matrix.columns]
print(f"\n【资本充足率组】(存在{len(capital_exists)}个特征)")
for f1 in capital_exists:
    for f2 in capital_exists:
        if f1 != f2 and capital_exists.index(f1) < capital_exists.index(f2):
            print(f"  {f1} <-> {f2}: {corr_matrix.loc[f1, f2]:.4f}")

# 贷款相关组
loan_group = [f for f in corr_matrix.columns if 'loan' in f.lower() or 'advance' in f.lower()]
print(f"\n【贷款相关组】(共{len(loan_group)}个特征)")
for i, f1 in enumerate(loan_group[:5]):
    for f2 in loan_group[i+1:6]:
        if abs(corr_matrix.loc[f1, f2]) > 0.7:
            print(f"  {f1[:40]} <-> {f2[:40]}: {corr_matrix.loc[f1, f2]:.4f}")

# 流动性组
liquidity_group = [f for f in corr_matrix.columns if 'liquid' in f.lower() or 'deposit' in f.lower()]
print(f"\n【流动性组】(共{len(liquidity_group)}个特征)")
for i, f1 in enumerate(liquidity_group[:5]):
    for f2 in liquidity_group[i+1:6]:
        if abs(corr_matrix.loc[f1, f2]) > 0.7:
            print(f"  {f1[:40]} <-> {f2[:40]}: {corr_matrix.loc[f1, f2]:.4f}")

# 盈利能力组
profit_group = ['Net_income', 'Return_on_average_equity_(ROAE)']
profit_exists = [f for f in profit_group if f in corr_matrix.columns]
profit_exists.extend([f for f in corr_matrix.columns if 'interest' in f.lower() and 'income' in f.lower()][:3])
print(f"\n【盈利能力组】(共{len(profit_exists)}个特征)")
for i, f1 in enumerate(profit_exists[:5]):
    for f2 in profit_exists[i+1:6]:
        if abs(corr_matrix.loc[f1, f2]) > 0.5:
            print(f"  {f1[:40]} <-> {f2[:40]}: {corr_matrix.loc[f1, f2]:.4f}")

print("\n" + "="*80)
print("分析完成！")

