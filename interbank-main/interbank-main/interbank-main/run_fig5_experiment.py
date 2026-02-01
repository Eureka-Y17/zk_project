"""
复现论文 Fig.5 实验：不同攻击率、不同季度下各 GNN 模型的信用评级预测准确率。

实验设计（与论文一致）：
- 时间：2019Q1–2023Q4（按季度）
- 攻击率：0%, 5%, 10%, 15%, 20%, 25%
- 模型：GCN, GAT, TGAR, SAGNN, PSAGNN（仓库已实现；论文中 RGCN/ProGNN/STABLE 等未实现则仅绘制已有模型）
- 指标：Accuracy (%)

用法：
  # 仅运行部分任务（示例：2022 年、0% 和 10% 攻击率、GCN 与 PSAGNN）
  python run_fig5_experiment.py --years 2022 --attack_rates 0 0.1 --models GCN PSAGNN --epochs 200

  # 完整复现（所有季度、所有攻击率、所有模型，耗时较长）
  python run_fig5_experiment.py --epochs 200

  # 仅根据已有 results/fig5_results.csv 绘图
  python run_fig5_experiment.py --plot_only

结果将写入 results/fig5_results.csv，并生成 results/fig5_accuracy_curves.png。
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIG5_CSV = RESULTS_DIR / "fig5_results.csv"

# 实验默认范围（与论文 Fig.5 一致）
DEFAULT_YEARS = [2019, 2020, 2021, 2022, 2023]
DEFAULT_QUARTERS = [1, 2, 3, 4]
DEFAULT_ATTACK_RATES = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]
DEFAULT_MODELS = ["GCN", "GAT", "TGAR", "SAGNN", "PSAGNN"]


def quarters_needed_for(year: int, quarter: int) -> list[tuple[int, int]]:
    """load_data(year, Q) 需要的两个季度 (y, q)。"""
    if quarter == 1:
        return [(year - 1, 3), (year - 1, 4)]
    if quarter == 2:
        return [(year - 1, 4), (year, 1)]
    if quarter == 3:
        return [(year, 1), (year, 2)]
    # quarter == 4
    return [(year, 2), (year, 3)]


def ensure_attack_data(attack_rate: float, year: int, quarter: int) -> None:
    """若 attack_rate > 0，确保该季度攻击数据存在；缺失则调用 attack.py 生成。"""
    if attack_rate <= 0:
        return
    rate_str = str(attack_rate)
    nodes_dir = PROJECT_ROOT / "datasets" / f"nodes{rate_str}"
    edges_dir = PROJECT_ROOT / "datasets" / f"edges{rate_str}"
    need_nodes = nodes_dir / f"{year}Q{quarter}.csv"
    need_edges = edges_dir / f"edge_{year}Q{quarter}.csv"
    if need_nodes.exists() and need_edges.exists():
        return
    attack_py = PROJECT_ROOT / "methods" / "credit_rating_under_attack" / "attack_methods" / "attack.py"
    cmd = [
        sys.executable,
        str(attack_py),
        "--year", str(year),
        "--Q", str(quarter),
        "--attack_rate", rate_str,
    ]
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True, timeout=300)
    return


def run_credit_rating(year: int, quarter: int, attack_rate: float, model: str, epochs: int) -> float | None:
    """跑 credit_rating/train.py（GCN/GAT/TGAR），返回 accuracy 或 None。"""
    train_py = PROJECT_ROOT / "methods" / "credit_rating" / "train.py"
    cmd = [
        sys.executable,
        str(train_py),
        "--year", str(year),
        "--quarter", str(quarter),
        "--attack-rate", str(attack_rate),
        "--net", model,
        "--epochs", str(epochs),
    ]
    try:
        out = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=3600,
        )
        text = (out.stdout or "") + (out.stderr or "")
    except subprocess.TimeoutExpired:
        return None
    # 从 classification report 中解析 accuracy 行，例如 "    accuracy                        0.69283      4548"
    m = re.search(r"\s+accuracy\s+([\d.]+)\s+\d+", text)
    if m:
        return float(m.group(1))
    return None


def run_credit_rating_under_attack(year: int, quarter: int, attack_rate: float, model: str, epochs: int) -> float | None:
    """跑 credit_rating_under_attack/methods/train.py（SAGNN/PSAGNN），返回 accuracy 或 None。"""
    train_py = PROJECT_ROOT / "methods" / "credit_rating_under_attack" / "methods" / "train.py"
    cmd = [
        sys.executable,
        str(train_py),
        "--method", model,
        "--year", str(year),
        "--Q", str(quarter),
        "--attack_rate", str(attack_rate),
        "--epochs", str(epochs),
    ]
    try:
        out = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=3600,
        )
        text = (out.stdout or "") + (out.stderr or "")
    except subprocess.TimeoutExpired:
        return None
    m = re.search(r"Accuracy:\s*([\d.]+)", text, re.I)
    if m:
        return float(m.group(1))
    # 有时最后一行就是数字
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if re.match(r"^[\d.]+$", line):
            v = float(line)
            if 0 <= v <= 1:
                return v
    return None


def run_one(year: int, quarter: int, attack_rate: float, model: str, epochs: int) -> float | None:
    if model in ("SAGNN", "PSAGNN"):
        return run_credit_rating_under_attack(year, quarter, attack_rate, model, epochs)
    return run_credit_rating(year, quarter, attack_rate, model, epochs)


def load_existing_results() -> pd.DataFrame:
    if not FIG5_CSV.exists():
        return pd.DataFrame(columns=["year", "quarter", "attack_rate", "model", "accuracy"])
    return pd.read_csv(FIG5_CSV)


def save_results(df: pd.DataFrame) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(FIG5_CSV, index=False)


def plot_fig5(csv_path: Path | None = None, out_path: Path | None = None) -> None:
    """绘制 Fig.5 风格图：6 个子图（按攻击率），横轴季度，纵轴 Accuracy (%)。"""
    import matplotlib.pyplot as plt

    csv_path = csv_path or FIG5_CSV
    out_path = out_path or RESULTS_DIR / "fig5_accuracy_curves.png"
    if not csv_path.exists():
        print(f"未找到结果文件: {csv_path}，请先运行实验。")
        return

    df = pd.read_csv(csv_path)
    if df.empty:
        print("结果文件为空，无法绘图。")
        return

    df["time"] = df["year"].astype(str) + "Q" + df["quarter"].astype(str)
    df = df.sort_values(["year", "quarter"])
    attack_rates = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]
    # 只保留存在的攻击率
    attack_rates = [ar for ar in attack_rates if ar in df["attack_rate"].values]
    models_order = ["GCN", "GAT", "TGAR", "SAGNN", "PSAGNN"]
    models = [m for m in models_order if m in df["model"].values]
    if not models:
        models = sorted(df["model"].unique().tolist())

    # 颜色与标记（与论文 Fig.5 风格接近）
    colors = ["#000000", "#1f77b4", "#9467bd", "#8c564b", "#2ca02c", "#ff7f0e", "#d62728", "#e377c2", "#7f7f7f", "#bcbd22"]
    markers = ["o", "s", "*", "P", "D", "v", "^", "p", "h", "X"]
    model_style = {m: {"color": colors[i % len(colors)], "marker": markers[i % len(markers)]} for i, m in enumerate(models)}

    n_ar = len(attack_rates)
    if n_ar == 0:
        print("没有可用的攻击率数据。")
        return
    rows, cols = 2, 3
    fig, axes = plt.subplots(rows, cols, figsize=(14, 8), sharey=True)
    axes = axes.flatten()

    for idx, ar in enumerate(attack_rates):
        if idx >= len(axes):
            break
        ax = axes[idx]
        sub = df[df["attack_rate"] == ar]
        times = sorted(sub["time"].unique(), key=lambda t: (int(t[:4]), int(t[5])))
        x_pos = list(range(len(times)))
        for m in models:
            mdf = sub[sub["model"] == m].drop_duplicates(subset=["time"], keep="last")
            accs = []
            for t in times:
                row = mdf[mdf["time"] == t]
                accs.append(float(row["accuracy"].iloc[0]) * 100.0 if len(row) else None)
            valid = [(i, a) for i, a in enumerate(accs) if a is not None]
            if not valid:
                continue
            xs = [x_pos[i] for i, _ in valid]
            ys = [a for _, a in valid]
            ax.plot(xs, ys, label=m, **model_style[m], markersize=6, linewidth=1.5)
        subplot_labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
        label = subplot_labels[idx] if idx < len(subplot_labels) else ""
        ax.set_title(f"{label} Attack rate: {int(ar*100)}%")
        ax.set_ylabel("Accuracy (%)")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(times, rotation=45, ha="right", fontsize=8)
        ax.set_ylim(20, 70)
        ax.grid(True, alpha=0.3)

    for j in range(n_ar, len(axes)):
        axes[j].set_visible(False)
    fig.legend(
        labels=models,
        loc="upper center",
        ncol=min(5, len(models)),
        bbox_to_anchor=(0.5, 1.02),
        frameon=True,
    )
    fig.suptitle("Results of the performance of credit rating predicting in a test of different quarters on different attack rates.", fontsize=10, y=1.06)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"已保存图表: {out_path}")


def main():
    ap = argparse.ArgumentParser(description="复现论文 Fig.5 实验")
    ap.add_argument("--years", type=int, nargs="+", default=DEFAULT_YEARS, help="年份列表")
    ap.add_argument("--quarters", type=int, nargs="+", default=DEFAULT_QUARTERS, help="季度列表")
    ap.add_argument("--attack_rates", type=float, nargs="+", default=DEFAULT_ATTACK_RATES, help="攻击率列表")
    ap.add_argument("--models", type=str, nargs="+", default=DEFAULT_MODELS, help="模型列表")
    ap.add_argument("--epochs", type=int, default=200, help="训练轮数")
    ap.add_argument("--plot_only", action="store_true", help="仅根据已有 CSV 绘图")
    ap.add_argument("--skip_existing", action="store_true", default=True, help="跳过已有 (year,quarter,attack_rate,model) 记录")
    args = ap.parse_args()

    if args.plot_only:
        plot_fig5()
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    existing = load_existing_results()
    rows = []
    tasks = []
    for year in args.years:
        for quarter in args.quarters:
            for attack_rate in args.attack_rates:
                if attack_rate > 0:
                    for (y, q) in quarters_needed_for(year, quarter):
                        ensure_attack_data(attack_rate, y, q)
                for model in args.models:
                    tasks.append((year, quarter, attack_rate, model))
    total = len(tasks)
    for i, (year, quarter, attack_rate, model) in enumerate(tasks):
        if args.skip_existing and not existing.empty:
            mask = (
                (existing["year"] == year)
                & (existing["quarter"] == quarter)
                & (existing["attack_rate"] == attack_rate)
                & (existing["model"] == model)
            )
            if mask.any():
                continue
        print(f"[{i+1}/{total}] year={year} Q{quarter} attack_rate={attack_rate} model={model}")
        acc = run_one(year, quarter, attack_rate, model, args.epochs)
        if acc is not None:
            rows.append({"year": year, "quarter": quarter, "attack_rate": attack_rate, "model": model, "accuracy": acc})
            df_new = pd.DataFrame(rows)
            if not existing.empty:
                df_combined = pd.concat([existing, df_new], ignore_index=True)
                df_combined = df_combined.drop_duplicates(subset=["year", "quarter", "attack_rate", "model"], keep="last")
            else:
                df_combined = df_new.drop_duplicates(subset=["year", "quarter", "attack_rate", "model"], keep="last")
            save_results(df_combined)
            existing = load_existing_results()
        else:
            print(f"  未得到 accuracy，跳过。")

    df_final = load_existing_results()
    if not df_final.empty:
        save_results(df_final)
    plot_fig5()
    print("完成。")


if __name__ == "__main__":
    main()
