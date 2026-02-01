"""
绘制不同模型在多个季度上的准确率折线图。

数据来源：
- 基线模型（GCN/GAT/TGAR）：由 methods/credit_rating/train.py 在运行结束后写入
  results/classification_report_YYYYQX.txt（原有），你也可以手工整理为 CSV。
- 模块四：module4/module4_rating_prediction.py 会把结果自动写入
  results/module4_results.csv，包含 year / quarter / model / accuracy / macro_f1。

本脚本假设你已经准备好了 results/baseline_results.csv 和 results/module4_results.csv，
格式统一为：
    year,quarter,attack_rate,model,accuracy
"""

import os
from typing import List

import matplotlib.pyplot as plt
import pandas as pd


def _get_project_root() -> str:
    import os
    return os.path.dirname(os.path.abspath(__file__))


def load_all_results() -> pd.DataFrame:
    """
    从 results 目录中读取 baseline_results.csv 和 module4_results.csv，
    合并为一个 DataFrame，列至少包括：
        year, quarter, attack_rate, model, accuracy
    """
    root = _get_project_root()
    results_dir = os.path.join(root, "results")

    dfs: List[pd.DataFrame] = []

    # 1) 基线模型（如果你整理好了 baseline_results.csv）
    baseline_csv = os.path.join(results_dir, "baseline_results.csv")
    if os.path.exists(baseline_csv):
        df_base = pd.read_csv(baseline_csv)
        dfs.append(df_base)

    # 2) 模块四结果（module4_results.csv 中已经有 year/quarter/model/accuracy）
    module4_csv = os.path.join(results_dir, "module4_results.csv")
    if os.path.exists(module4_csv):
        df_m4 = pd.read_csv(module4_csv)
        # 如果没有 attack_rate 列，默认设置为 0
        if "attack_rate" not in df_m4.columns:
            df_m4["attack_rate"] = 0
        dfs.append(df_m4)

    if not dfs:
        raise FileNotFoundError(
            f"在 {results_dir} 下未找到 baseline_results.csv 或 module4_results.csv，"
            f"请先运行基线模型和模块四脚本，并准备好结果文件。"
        )

    df_all = pd.concat(dfs, ignore_index=True)
    return df_all


def plot_by_attack_rate(df: pd.DataFrame, out_file: str = None):
    """
    按 attack_rate 生成折线图。
    - 横轴：时间（year+quarter）
    - 纵轴：Accuracy (%)
    - 多条曲线：不同模型

    如果同时有多个 attack_rate，会画成 2x3 子图布局；
    如果只有 attack_rate=0，则只画一个子图。
    """
    # 生成 time 字段，例如 2019Q1
    df = df.copy()
    df["time"] = df["year"].astype(str) + "Q" + df["quarter"].astype(str)
    df = df.sort_values(["year", "quarter"])

    attack_rates = sorted(df["attack_rate"].unique())

    # 子图布局：最多 6 个 attack_rate，对应 2x3
    n = len(attack_rates)
    if n == 1:
        fig, axes = plt.subplots(1, 1, figsize=(8, 4))
        axes = [axes]
    else:
        rows = 2
        cols = 3
        fig, axes = plt.subplots(rows, cols, figsize=(15, 8), sharex=False, sharey=False)
        axes = axes.flatten()

    for idx, ar in enumerate(attack_rates):
        if idx >= len(axes):
            break
        ax = axes[idx]
        sub = df[df["attack_rate"] == ar]
        models = sorted(sub["model"].unique())

        for m in models:
            mdf = sub[sub["model"] == m]
            ax.plot(
                mdf["time"],
                mdf["accuracy"] * 100.0,
                marker="o",
                label=m,
            )

        ax.set_title(f"Attack Rate: {ar}%")
        ax.set_ylabel("Accuracy (%)")
        ax.set_xticks(range(len(sub["time"].unique())))
        ax.set_xticklabels(sorted(sub["time"].unique()), rotation=45, fontsize=8)

    # 统一图例
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(6, len(labels)))

    fig.tight_layout(rect=[0, 0, 1, 0.90])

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

