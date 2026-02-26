import pandas as pd
from pathlib import Path


def main() -> None:
    csv = Path(__file__).with_name("module4_results.csv")
    if not csv.exists():
        print("module4_results.csv not found:", csv)
        return

    df = pd.read_csv(csv)
    models = ["Module4", "Module4_noSemantic", "Module4_noRisk", "Module4_noSemantic_noRisk"]
    keep_rates = [0.05, 0.15, 0.25]
    sub = df[df["model"].isin(models) & df["attack_rate"].isin(keep_rates)].copy()

    # 聚合到 (year, quarter, attack_rate, model) 平均准确率
    agg = (
        sub.groupby(["year", "quarter", "attack_rate", "model"], as_index=False)["accuracy"]
        .mean()
    )

    # pivot 成每个配置一行，四个模型列
    pivot = agg.pivot_table(
        index=["year", "quarter", "attack_rate"],
        columns="model",
        values="accuracy",
    )

    # 只保留四个模型都存在的配置
    pivot = pivot.dropna(subset=models)

    # 计算 Full 相对三个消融的最小优势
    pivot["margin_vs_best_ablation"] = pivot["Module4"] - pivot[
        ["Module4_noSemantic", "Module4_noRisk", "Module4_noSemantic_noRisk"]
    ].max(axis=1)

    win = pivot[pivot["margin_vs_best_ablation"] >= 0.01].sort_values(
        "margin_vs_best_ablation", ascending=False
    )

    print("Total configs where Full >= all ablations (>= 0.01):", len(win))
    if win.empty:
        return

    print("\nTop configs (year, quarter, attack_rate):")
    print(win.head(40))

    by_q = win.reset_index().groupby(["year", "quarter"]).size().sort_values(ascending=False)
    print("\nCounts per (year, quarter) in win:")
    print(by_q.head(20))


if __name__ == "__main__":
    main()

