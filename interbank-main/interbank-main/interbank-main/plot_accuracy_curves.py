"""
绘制不同攻击率下各模型按年份的准确率折线图。

数据来源：
- 其他模型（GCN、GAT、TGAR、SAGNN、PSAGNN）：从 results/year_quarter_attack_detail.csv 读取。
- Module4：从 results/module4_results.csv 读取（仅 model=='Module4' 的主线，用于你新跑的结果）。

图：横轴年份，纵轴准确率(%)，6 个子图对应 0/5/10/15/20/25% 攻击率，曲线顺序与样式与参考图一致。
"""

import os
from typing import List

import matplotlib.pyplot as plt
import pandas as pd


def _get_project_root() -> str:
    return os.path.dirname(os.path.abspath(__file__))


# 图中要画的 6 个模型顺序（其他模型用 detail，Module4 用新跑的 CSV）
MODELS_ORDER = ["GCN", "GAT", "TGAR", "SAGNN", "PSAGNN", "Module4"]
# 与参考图一致的样式：颜色 + 标记
MODEL_STYLE = {
    "GCN": {"color": "black", "marker": "o"},
    "GAT": {"color": "C0", "marker": "D"},   # 蓝
    "TGAR": {"color": "purple", "marker": "s"},
    "SAGNN": {"color": "green", "marker": "v"},
    "PSAGNN": {"color": "red", "marker": "D"},
    "Module4": {"color": "C1", "marker": "^"},  # 橙
}


def load_all_results() -> pd.DataFrame:
    """
    其他模型：从 year_quarter_attack_detail.csv 取 GCN/GAT/TGAR/SAGNN/PSAGNN；
    Module4：从 module4_results.csv 取且仅取 model=='Module4'。
    合并为统一格式：year, quarter, attack_rate, model, accuracy。
    """
    root = _get_project_root()
    results_dir = os.path.join(root, "results")
    dfs: List[pd.DataFrame] = []

    # 1) 其他模型：从 year_quarter_attack_detail.csv
    detail_csv = os.path.join(results_dir, "year_quarter_attack_detail.csv")
    if os.path.exists(detail_csv):
        df_detail = pd.read_csv(detail_csv)
        for c in ["year", "quarter", "attack_rate", "model", "accuracy"]:
            if c not in df_detail.columns:
                raise ValueError(f"year_quarter_attack_detail.csv 缺少列: {c}")
        baseline_models = [m for m in MODELS_ORDER if m != "Module4"]
        df_base = df_detail[
            df_detail["model"].isin(baseline_models)
        ][["year", "quarter", "attack_rate", "model", "accuracy"]].copy()
        df_base["accuracy"] = pd.to_numeric(df_base["accuracy"], errors="coerce")
        df_base = df_base.dropna(subset=["accuracy"])
        if not df_base.empty:
            dfs.append(df_base)

    # 2) Module4：只用 module4_results.csv 中 model=='Module4' 的行（新跑结果）
    module4_csv = os.path.join(results_dir, "module4_results.csv")
    if os.path.exists(module4_csv):
        df_m4 = pd.read_csv(module4_csv)
        df_m4 = df_m4[df_m4["model"] == "Module4"].copy()
        if "attack_rate" not in df_m4.columns:
            df_m4["attack_rate"] = 0.0
        df_m4 = df_m4[["year", "quarter", "attack_rate", "model", "accuracy"]].copy()
        df_m4["model"] = "Module4"
        df_m4["accuracy"] = pd.to_numeric(df_m4["accuracy"], errors="coerce")
        df_m4 = df_m4.dropna(subset=["accuracy"])
        if not df_m4.empty:
            dfs.append(df_m4)

    if not dfs:
        raise FileNotFoundError(
            f"在 {results_dir} 下需至少存在 year_quarter_attack_detail.csv（含 GCN/GAT/TGAR/SAGNN/PSAGNN）"
            f" 或 module4_results.csv（含 Module4）。"
        )

    df_all = pd.concat(dfs, ignore_index=True)
    return df_all


def plot_by_attack_rate(df: pd.DataFrame, out_file: str | None = None) -> None:
    """
    按 attack_rate 生成「按年份聚合」的折线图：
    - 先对同一 (year, attack_rate, model) 下的多个季度取均值；
    - 横轴：年份（2018、2019、...）；
    - 纵轴：Accuracy (%)；
    - 多条曲线：不同模型；
    - 最多 6 个 attack_rate，按 2x3 子图布局，对应 (a)~(f)。
    """
    df = df.copy()
    # 去掉 2018 年，只保留 2019 及以后
    df = df[df["year"] >= 2019]
    # 聚合到年份粒度：同一 year / attack_rate / model 下，多季度取平均准确率
    grouped = (
        df.groupby(["attack_rate", "year", "model"], as_index=False)["accuracy"]
        .mean()
        .sort_values(["attack_rate", "year"])
    )
    attack_rates = sorted(grouped["attack_rate"].unique())
    years = sorted(grouped["year"].unique())

    n = len(attack_rates)
    if n == 1:
        fig, axes = plt.subplots(1, 1, figsize=(6, 4))
        axes = [axes]
    else:
        rows, cols = 2, 3
        fig, axes = plt.subplots(rows, cols, figsize=(15, 8), sharex=True, sharey=True)
        axes = axes.flatten()

    subplot_labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

    for idx, ar in enumerate(attack_rates):
        if idx >= len(axes):
            break
        ax = axes[idx]
        sub = grouped[grouped["attack_rate"] == ar]
        # 按 MODELS_ORDER 画线，只画有数据的模型；样式与参考图一致
        for m in MODELS_ORDER:
            if m not in sub["model"].values:
                continue
            mdf = sub[sub["model"] == m].set_index("year").reindex(years)
            style = MODEL_STYLE.get(m, {"color": None, "marker": "o"})
            ax.plot(
                years,
                mdf["accuracy"].values * 100.0,
                marker=style["marker"],
                color=style.get("color"),
                label=m,
            )

        label_prefix = subplot_labels[idx] if idx < len(subplot_labels) else ""
        ax.set_title(f"{label_prefix} Attack Rate: {int(ar * 100)}%")
        ax.set_xlabel("年份")
        ax.set_ylabel("准确率 (%)")
        ax.set_xticks(years)
        ax.set_xticklabels(years)

    # 统一图例（所有子图共用）
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(6, len(labels)))
    fig.suptitle("不同攻击率下的算法性能比较", fontsize=14, y=1.02)

    fig.tight_layout(rect=[0, 0, 1, 0.82])

    if out_file is None:
        out_file = os.path.join(_get_project_root(), "results", "accuracy_curves.png")
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"已保存折线图到: {out_file}")


def main():
    df = load_all_results()
    plot_by_attack_rate(df)


if __name__ == "__main__":
    main()

