# -*- coding: utf-8 -*-
"""
从 module4_results.csv 读取消融实验结果，生成论文风格图表：
(a) 箱线图：不同变体（Full / w/o Semantic / w/o Risk / w/o Both）的 Accuracy 分布
(b) 热力图：各季度 × 攻击率下的 Accuracy（完整模型）

支持扩展消融：多季度、多种子；同配置多结果取均值用于热力图。
默认仅使用「选定季度」子集画图；加 --all 则使用全部季度。

用法：
  python plot_ablation_figures.py           # 选定季度（默认）
  python plot_ablation_figures.py --all     # 全部季度
"""
import argparse
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 消融实验范围：2019-2023 全部季度（排除 2023Q4），攻击率 5%/15%/25%
ABLATION_QUARTERS = [(y, q) for y in range(2019, 2024) for q in range(1, 5) if (y, q) != (2023, 4)]
# 选定季度：跨年、跨季的代表性子集，用于生成不拥挤的图
SELECTED_QUARTERS = [
    (2020, 4), (2021, 1), (2021, 2), (2021, 3), (2022, 2), (2023, 2),
]
ABLATION_ATTACK_RATES = [0.05, 0.15, 0.25]

# model 列 -> 图例/轴标签
MODEL_LABELS = {
    "Module4": "Full",
    "Module4_noSemantic": "w/o Semantic",
    "Module4_noRisk": "w/o Risk",
    "Module4_noSemantic_noRisk": "w/o Both",
}


def load_ablation_df(csv_path: str, quarter_set: list) -> pd.DataFrame:
    """只保留消融实验需要的行（限定在 quarter_set 内），并统一标签。"""
    df = pd.read_csv(csv_path, encoding="utf-8")
    df["year"] = df["year"].astype(int)
    df["quarter"] = df["quarter"].astype(int)
    qset = set(quarter_set)
    df = df[
        df.apply(lambda r: (r["year"], r["quarter"]) in qset, axis=1)
        & (df["attack_rate"].isin(ABLATION_ATTACK_RATES))
    ].copy()
    df = df[df["model"].isin(MODEL_LABELS)].copy()
    df["variant"] = df["model"].map(MODEL_LABELS)
    df["accuracy"] = pd.to_numeric(df["accuracy"], errors="coerce")
    df = df.dropna(subset=["accuracy"])
    return df


def _agg_for_heatmap(ablation_df: pd.DataFrame) -> pd.DataFrame:
    """同一 (year, quarter, attack_rate, model) 多种子时取均值，用于热力图。"""
    return ablation_df.groupby(["year", "quarter", "attack_rate", "model", "variant"], as_index=False)["accuracy"].mean()


def plot_ablation_box_and_heatmap(ablation_df: pd.DataFrame, out_dir: str, row_order: list) -> None:
    """绘制 (a) 箱线图 (b) 热力图，保存到 out_dir。row_order 为季度标签顺序（如 2020Q4, 2021Q1, ...）。"""
    variant_order = ["Full", "w/o Semantic", "w/o Risk", "w/o Both"]
    ablation_df = ablation_df[ablation_df["variant"].isin(variant_order)]
    agg_df = _agg_for_heatmap(ablation_df)  # 热力图用聚合后的数据

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ----- (a) 箱线图：Accuracy by variant -----
    ax1 = axes[0]
    data_by_variant = [ablation_df[ablation_df["variant"] == v]["accuracy"].values for v in variant_order]
    bp = ax1.boxplot(data_by_variant, tick_labels=variant_order, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("lightgreen")
        patch.set_alpha(0.7)
    ax1.set_xlabel("Model Variant", fontsize=11)
    ax1.set_ylabel("Accuracy", fontsize=11)
    ax1.set_title("(a) Ablation: Accuracy by Variant", fontsize=12)
    ax1.set_ylim(0.35, 0.85)
    ax1.tick_params(axis="x", rotation=15)
    ax1.grid(axis="y", alpha=0.3)

    # ----- (b) 热力图：Quarter × Attack rate，仅 Full 模型（多种子取均值）-----
    ax2 = axes[1]
    full = agg_df[agg_df["variant"] == "Full"].copy()
    full["quarter_label"] = full["year"].astype(str) + "Q" + full["quarter"].astype(str)
    full = full.set_index(["quarter_label", "attack_rate"])["accuracy"].unstack(fill_value=np.nan)
    full = full.reindex(row_order)
    full.columns = [f"{int(100*c)}%" for c in full.columns]
    nrows, ncols = full.shape
    im = ax2.imshow(full.values, cmap="RdYlGn", aspect="auto", vmin=0.40, vmax=0.80)
    ax2.set_xticks(range(len(full.columns)))
    ax2.set_xticklabels(full.columns)
    ax2.set_yticks(range(len(full.index)))
    ax2.set_yticklabels(full.index)
    fontsize = 8 if nrows > 10 else 10
    for i in range(len(full.index)):
        for j in range(len(full.columns)):
            val = full.values[i, j]
            txt = f"{val:.3f}" if not np.isnan(val) else "-"
            ax2.text(j, i, txt, ha="center", va="center", fontsize=fontsize)
    plt.colorbar(im, ax=ax2, label="Accuracy")
    ax2.set_xlabel("Attack Rate", fontsize=11)
    ax2.set_ylabel("Quarter", fontsize=11)
    ax2.set_title("(b) Full Model: Accuracy (Quarter × Attack Rate)", fontsize=12)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "ablation_study_fig.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"已保存: {out_path}")

    # ----- 额外：四变体热力图 2×2（多种子取均值）-----
    fig2, axes2 = plt.subplots(2, 2, figsize=(10, max(8, nrows * 0.35)))
    for idx, v in enumerate(variant_order):
        ax = axes2.flat[idx]
        sub = agg_df[agg_df["variant"] == v].copy()
        sub["quarter_label"] = sub["year"].astype(str) + "Q" + sub["quarter"].astype(str)
        pivot = sub.set_index(["quarter_label", "attack_rate"])["accuracy"].unstack(fill_value=np.nan)
        pivot = pivot.reindex(row_order)
        pivot.columns = [f"{int(100*c)}%" for c in pivot.columns]
        ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto", vmin=0.40, vmax=0.80)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=8 if nrows > 10 else 10)
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j]
                txt = f"{val:.3f}" if not np.isnan(val) else "-"
                ax.text(j, i, txt, ha="center", va="center", fontsize=fontsize)
        ax.set_title(v, fontsize=11)
        ax.set_xlabel("Attack Rate")
        ax.set_ylabel("Quarter")
    plt.suptitle("Ablation: Accuracy by Quarter and Attack Rate", fontsize=12, y=1.02)
    plt.tight_layout()
    out_path2 = os.path.join(out_dir, "ablation_heatmaps_4variants.png")
    plt.savefig(out_path2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"已保存: {out_path2}")


def main():
    parser = argparse.ArgumentParser(description="消融实验图表：箱线图 + 热力图")
    parser.add_argument("--all", action="store_true", help="使用全部季度；默认仅使用选定季度")
    args = parser.parse_args()

    quarter_set = ABLATION_QUARTERS if args.all else SELECTED_QUARTERS
    row_order = [f"{y}Q{q}" for y, q in quarter_set]

    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "module4_results.csv")
    if not os.path.isfile(csv_path):
        print(f"未找到 {csv_path}")
        return
    df = load_ablation_df(csv_path, quarter_set)
    if df.empty:
        print("没有找到消融实验数据。需在选定季度内有记录，攻击率 5%/15%/25%，四种 model。")
        return
    print(f"共加载 {len(df)} 条消融记录（季度: {', '.join(row_order)}）。")
    plot_ablation_box_and_heatmap(df, script_dir, row_order)


if __name__ == "__main__":
    main()
