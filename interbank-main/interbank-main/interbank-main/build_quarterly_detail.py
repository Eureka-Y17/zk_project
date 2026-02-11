"""
根据 all_results_organized.csv（季度级运行结果）与 paper_fig5_supplement.csv（年度补充），
生成「年 + 季度」细分的准确率详细表，对应论文 Fig.5 的季度粒度。

输出：
- results/year_quarter_attack_detail.csv：长表 (year, quarter, attack_rate, model, accuracy, source)
- results/year_quarter_attack_wide.csv：宽表，按 (year, quarter, attack_rate) 一行，列为各模型

仅包含 2019–2023 年；source 标明 quarterly_run（来自实验）或 yearly_avg（来自年度补充按季度展开）。
"""

import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
ALL_ORGANIZED = RESULTS_DIR / "all_results_organized.csv"
PAPER_SUPPLEMENT = RESULTS_DIR / "paper_fig5_supplement.csv"
OUT_DETAIL = RESULTS_DIR / "year_quarter_attack_detail.csv"
OUT_WIDE = RESULTS_DIR / "year_quarter_attack_wide.csv"

MODELS_ORDER = [
    "GCN", "GAT", "TGAR", "HFTCRNet", "DPTAP",
    "RGCN", "ProGNN", "STABLE", "GraphMAE", "RTGCN", "NoisyGNN",
    "SAGNN", "PSAGNN", "Module4",
]


def main():
    # 1) 季度级运行结果
    if not ALL_ORGANIZED.exists():
        print(f"未找到 {ALL_ORGANIZED}，请先运行 extract_and_organize_results.py")
        return
    df_run = pd.read_csv(ALL_ORGANIZED)
    df_run = df_run[(df_run["year"] >= 2019) & (df_run["year"] <= 2023)]
    df_run["source"] = "quarterly_run"
    # 同一 (year, quarter, attack_rate, model) 取一条（若有重复取最后）
    df_run = df_run.drop_duplicates(subset=["year", "quarter", "attack_rate", "model"], keep="last")

    # 2) 年度补充按季度展开（仅填充运行结果中不存在的组合）
    run_keys = set(
        (int(r["year"]), int(r["quarter"]), float(r["attack_rate"]), r["model"])
        for _, r in df_run.iterrows()
    )
    supplement_rows = []
    if PAPER_SUPPLEMENT.exists():
        sup = pd.read_csv(PAPER_SUPPLEMENT)
        for _, row in sup.iterrows():
            y, ar, model, acc = int(row["year"]), float(row["attack_rate"]), row["model"], float(row["mean_accuracy"])
            if y < 2019 or y > 2023:
                continue
            for q in [1, 2, 3, 4]:
                if (y, q, ar, model) in run_keys:
                    continue
                supplement_rows.append({
                    "year": y, "quarter": q, "attack_rate": ar, "model": model,
                    "accuracy": round(acc, 4), "source": "yearly_avg",
                })
    df_sup = pd.DataFrame(supplement_rows)

    # 3) 合并，运行结果优先
    df = pd.concat([df_run, df_sup], ignore_index=True)
    df = df.drop_duplicates(subset=["year", "quarter", "attack_rate", "model"], keep="first")
    df = df.sort_values(["attack_rate", "year", "quarter", "model"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DETAIL, index=False, encoding="utf-8")
    print(f"已写入季度长表: {OUT_DETAIL}（{len(df)} 行）")

    # 4) 宽表：每行 (year, quarter, attack_rate)，列为各模型
    lines = [
        "# 按年、季度、攻击率细分的准确率（对应 Fig.5 季度粒度）",
        "# 2019–2023，每年 4 个季度；source 见 year_quarter_attack_detail.csv",
        "",
    ]
    for ar in sorted(df["attack_rate"].unique()):
        sub = df[df["attack_rate"] == ar].copy()
        sub["year"] = sub["year"].astype(int)
        sub["quarter"] = sub["quarter"].astype(int)
        pivot = sub.pivot_table(
            index=["year", "quarter"],
            columns="model",
            values="accuracy",
            aggfunc="first",
        )
        pivot = pivot.reindex(columns=MODELS_ORDER)
        lines.append(f"## 攻击率: {ar}")
        lines.append("年份,季度," + ",".join(MODELS_ORDER))
        for (y, q) in sorted(pivot.index.tolist()):
            row = pivot.loc[(y, q)]
            vals = [str(y), str(q)]
            for c in MODELS_ORDER:
                v = row.get(c)
                vals.append(f"{float(v):.3f}" if pd.notna(v) else "-")
            lines.append(",".join(vals))
        lines.append("")
    with open(OUT_WIDE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"已写入季度宽表: {OUT_WIDE}")

    print("完成。可用 year_quarter_attack_detail.csv 做分析，year_quarter_attack_wide.csv 按攻击率分块查看。")


if __name__ == "__main__":
    main()
