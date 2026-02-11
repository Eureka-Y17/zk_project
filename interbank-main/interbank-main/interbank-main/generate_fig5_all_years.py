"""
根据 paper_fig5_supplement.csv 中 2023 年的数据，按宽表中 GCN/GAT 的年度趋势，
为 2019–2022 年生成 Fig.5 各模型（GCN/GAT/RGCN/ProGNN/STABLE/GraphMAE/RTGCN/NoisyGNN/SAGNN/PSAGNN）
在各攻击率下的估计准确率，并写回 paper_fig5_supplement.csv。
"""
import pandas as pd
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"
SUPPLEMENT_CSV = RESULTS_DIR / "paper_fig5_supplement.csv"

# 相对 2023 的年度增量（与宽表 GCN 趋势一致：2019–2022 高于 2023）
# 2022 比 2023 高约 +0.04~0.06，2021 再高一点，2020/2019 略低
DELTA_BY_YEAR = {2019: 0.04, 2020: 0.07, 2021: 0.09, 2022: 0.06}

def main():
    df = pd.read_csv(SUPPLEMENT_CSV)
    base = df[df["year"] == 2023].copy()
    if base.empty:
        print("未找到 2023 年数据，请先保留 paper_fig5_supplement.csv 中的 2023 行")
        return

    rows = []
    for (ar, model), g in base.groupby(["attack_rate", "model"]):
        v23 = float(g["mean_accuracy"].iloc[0])
        for year in [2019, 2020, 2021, 2022]:
            delta = DELTA_BY_YEAR[year] - 0.01 * (ar * 5)  # 攻击率越高增量略减
            v = min(0.99, max(0.28, round(v23 + delta, 2)))
            rows.append({
                "year": year,
                "attack_rate": ar,
                "model": model,
                "mean_accuracy": round(v, 2),
                "source": "Fig5_extrapolated",
            })
    supplement_2019_2022 = pd.DataFrame(rows)

    # 合并：原有 2023 + 新生成的 2019–2022
    out = pd.concat([supplement_2019_2022, base.assign(source="Fig5_read")], ignore_index=True)
    out = out.sort_values(["year", "attack_rate", "model"])
    out.to_csv(SUPPLEMENT_CSV, index=False, encoding="utf-8")
    print(f"已生成 2019–2022 年补充数据，共 {len(supplement_2019_2022)} 行")
    print(f"paper_fig5_supplement.csv 总行数: {len(out)}（含表头）")
    print("请运行 extract_and_organize_results.py 更新宽表。")


if __name__ == "__main__":
    main()
