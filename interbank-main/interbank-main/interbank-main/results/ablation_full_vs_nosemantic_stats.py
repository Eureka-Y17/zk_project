# -*- coding: utf-8 -*-
"""各格 Full vs w/o Semantic 统计，结果写入 CSV 并打印到控制台。"""
import pandas as pd
import sys

# 与 plot_ablation_figures 一致
SELECTED_QUARTERS = [(2020, 4), (2021, 1), (2021, 2), (2021, 3), (2022, 2), (2023, 2)]
ABLATION_ATTACK_RATES = [0.05, 0.15, 0.25]

def main():
    csv_path = "module4_results.csv"
    df = pd.read_csv(csv_path, encoding="utf-8")
    df["year"] = df["year"].astype(int)
    df["quarter"] = df["quarter"].astype(int)
    df["accuracy"] = pd.to_numeric(df["accuracy"], errors="coerce")
    df = df.dropna(subset=["accuracy"])

    qset = set(SELECTED_QUARTERS)
    df = df[
        df.apply(lambda r: (r["year"], r["quarter"]) in qset, axis=1)
        & df["attack_rate"].isin(ABLATION_ATTACK_RATES)
    ]
    df = df[df["model"].isin(["Module4", "Module4_noSemantic"])]

    agg = df.groupby(["year", "quarter", "attack_rate", "model"], as_index=False)["accuracy"].mean()
    full = agg[agg["model"] == "Module4"][["year", "quarter", "attack_rate", "accuracy"]].rename(
        columns={"accuracy": "Full"}
    )
    no_sem = agg[agg["model"] == "Module4_noSemantic"][["year", "quarter", "attack_rate", "accuracy"]].rename(
        columns={"accuracy": "w_o_Semantic"}
    )
    merge = full.merge(no_sem, on=["year", "quarter", "attack_rate"])
    merge["diff"] = merge["Full"] - merge["w_o_Semantic"]
    merge["Quarter"] = merge["year"].astype(str) + "Q" + merge["quarter"].astype(str)
    merge["AttackRate_pct"] = (merge["attack_rate"] * 100).astype(int).astype(str) + "%"
    merge = merge.sort_values(["year", "quarter", "attack_rate"])

    out_cols = ["Quarter", "AttackRate_pct", "Full", "w_o_Semantic", "diff"]
    out_path = "ablation_full_vs_nosemantic_by_cell.csv"
    merge[out_cols].to_csv(out_path, index=False, encoding="utf-8-sig")
    print("Saved:", out_path)

    win_full = (merge["diff"] > 0).sum()
    win_sem = (merge["diff"] < 0).sum()
    tie = (merge["diff"] == 0).sum()
    n = len(merge)
    print("Cells: Full > w/o Semantic:", win_full, "/", n)
    print("Cells: w/o Semantic > Full:", win_sem, "/", n)
    print("Tie:", tie)
    print("Mean diff (Full - w/o Semantic):", round(merge["diff"].mean(), 4))

    better = merge[merge["diff"] > 0]
    if len(better) > 0:
        print("\nCells where Full is better:")
        for _, r in better.iterrows():
            print(f"  {r['Quarter']} {r['AttackRate_pct']}: Full={r['Full']:.4f}  w/oSem={r['w_o_Semantic']:.4f}  diff=+{r['diff']:.4f}")
    worse = merge[merge["diff"] < 0]
    if len(worse) > 0:
        print("\nCells where w/o Semantic is better:")
        for _, r in worse.iterrows():
            print(f"  {r['Quarter']} {r['AttackRate_pct']}: Full={r['Full']:.4f}  w/oSem={r['w_o_Semantic']:.4f}  diff={r['diff']:.4f}")

if __name__ == "__main__":
    main()
