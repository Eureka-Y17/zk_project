"""
根据 year_attack_summary_wide.csv 画年度折线图：

- 每个攻击率一个子图（最多 6 个：0, 0.05, 0.1, 0.15, 0.2, 0.25）
- 横轴：年份（2019–2023）
- 纵轴：Accuracy
- 多条线：不同模型（GCN / GAT / TGAR / HFTCRNet / DPTAP / SAGNN / PSAGNN / Module4 等）

用法（在项目根目录 interbank-main/interbank-main/interbank-main 下）：

    python plot_year_attack_summary.py

会在 results/ 目录下生成 year_attack_summary_wide_plot.png
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
SUMMARY_CSV = RESULTS_DIR / "year_attack_summary_wide.csv"
OUT_PNG = RESULTS_DIR / "year_attack_summary_wide_plot.png"


def parse_year_attack_summary(path: Path) -> Dict[float, pd.DataFrame]:
    """
    解析 year_attack_summary_wide.csv，返回 {attack_rate: df}。

    每个 df 形如：
        年份,GCN,GAT,TGAR,...,Module4
    数值列会转换为 float，'-' 转为 NaN。
    """
    sections: Dict[float, List[str]] = {}
    current_ar: float | None = None

    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("## 攻击率"):
                # 例如: "## 攻击率: 0.05"
                try:
                    ar_str = line.split(":", 1)[1].strip()
                    current_ar = float(ar_str)
                    sections[current_ar] = []
                except Exception:
                    current_ar = None
                continue
            if current_ar is None:
                # 说明行 / 注释，跳过
                continue
            # 收集该攻击率下的表格行（含表头和数据行）
            sections[current_ar].append(line)

    result: Dict[float, pd.DataFrame] = {}
    for ar, lines in sections.items():
        if not lines:
            continue
        header = lines[0].split(",")
        rows = [ln.split(",") for ln in lines[1:] if ln and not ln.startswith("##")]
        if not rows:
            continue
        df = pd.DataFrame(rows, columns=header)
        # 年份列转 int
        df["年份"] = df["年份"].astype(int)
        # 其它列把 '-' 转成 NaN，然后转 float
        for col in df.columns:
            if col == "年份":
                continue
            df[col] = df[col].replace("-", np.nan)
            df[col] = pd.to_numeric(df[col], errors="coerce")
        result[ar] = df
    return result


def plot_year_attack_summary() -> None:
    if not SUMMARY_CSV.exists():
        raise FileNotFoundError(f"未找到 {SUMMARY_CSV}，请先生成 year_attack_summary_wide.csv。")

    sections = parse_year_attack_summary(SUMMARY_CSV)
    if not sections:
        raise ValueError("未能从 year_attack_summary_wide.csv 解析出任何攻击率段落。")

    attack_rates = sorted(sections.keys())
    n = len(attack_rates)

    if n == 1:
        fig, axes = plt.subplots(1, 1, figsize=(6, 4))
        axes = [axes]
    else:
        rows, cols = 2, 3
        fig, axes = plt.subplots(rows, cols, figsize=(14, 8), sharex=False, sharey=False)
        axes = axes.flatten()

    # 只保留你关心的这几条曲线
    focus_models = ["GCN", "GAT", "TGAR", "SAGNN", "PSAGNN", "Module4"]

    for idx, ar in enumerate(attack_rates):
        if idx >= len(axes):
            break
        ax = axes[idx]
        df = sections[ar]
        years = df["年份"].values

        # 只画指定的几种模型（在当前攻击率段中真实存在的列）
        models = [m for m in focus_models if m in df.columns]
        for m in models:
            y = df[m].values.astype(float)
            if np.all(np.isnan(y)):
                continue
            ax.plot(
                years,
                y * 100.0,
                marker="o",
                label=m,
            )

        ax.set_title(f"Attack rate = {ar}")
        ax.set_xlabel("Year")
        ax.set_ylabel("Accuracy (%)")
        ax.set_xticks(years)
        ax.grid(True, alpha=0.3)

    # 统一图例
    handles, labels = [], []
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        for hh, ll in zip(h, l):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)
    if labels:
        fig.legend(handles, labels, loc="upper center", ncol=min(8, len(labels)))

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"已生成折线图: {OUT_PNG}")


def main() -> None:
    plot_year_attack_summary()


if __name__ == "__main__":
    main()

