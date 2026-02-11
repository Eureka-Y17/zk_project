"""
按“年份 × 攻击率 × 模型”汇总 Fig.5 实验结果。

前提：
- 先运行 `run_fig5_experiment.py`，生成 `results/fig5_results.csv`，其中应包含：
    year, quarter, attack_rate, model, accuracy

本脚本会：
1. 读取 `results/fig5_results.csv`
2. 按 (year, attack_rate, model) 聚合（对四个季度的 accuracy 取平均和标准差）
3. 把结果写到：
   - `results/year_attack_summary_long.csv`（长表：每行一个 year-attack_rate-model）
   - `results/year_attack_summary_wide.csv`（宽表：每个 attack_rate 一张透视表，列为模型）
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIG5_CSV = RESULTS_DIR / "fig5_results.csv"


def load_fig5_results() -> pd.DataFrame:
    if not FIG5_CSV.exists():
        raise FileNotFoundError(
            f"未找到 {FIG5_CSV}，请先运行 run_fig5_experiment.py 生成实验结果。"
        )
    df = pd.read_csv(FIG5_CSV)
    expected_cols = {"year", "quarter", "attack_rate", "model", "accuracy"}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"{FIG5_CSV} 缺少列: {missing}")
    return df


def summarize_by_year_and_attack(df: pd.DataFrame) -> pd.DataFrame:
    """
    对每个 (year, attack_rate, model) 聚合：
    - mean_accuracy：该年四个季度在该攻击率下的平均 accuracy
    - std_accuracy：四个季度 accuracy 的标准差
    - n_quarters：参与统计的季度数量
    """
    grouped = (
        df.groupby(["year", "attack_rate", "model"])["accuracy"]
        .agg(mean_accuracy="mean", std_accuracy="std", n_quarters="count")
        .reset_index()
    )
    # 排序：年从小到大，attack_rate 从小到大，模型按字母顺序
    grouped = grouped.sort_values(["year", "attack_rate", "model"]).reset_index(drop=True)
    return grouped


def save_long_and_wide(df_long: pd.DataFrame) -> None:
    """
    保存两份结果：
    1) year_attack_summary_long.csv：长表
    2) year_attack_summary_wide.csv：按 attack_rate 分多个 sheet 风格的宽表（一个 csv 用多块区分）
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1) 长表
    long_path = RESULTS_DIR / "year_attack_summary_long.csv"
    df_long.to_csv(long_path, index=False)

    # 2) 宽表：对每个 attack_rate 生成一个透视表并垂直拼接，中间插空行便于查看
    blocks = []
    for ar in sorted(df_long["attack_rate"].unique()):
        sub = df_long[df_long["attack_rate"] == ar]
        pivot = sub.pivot_table(
            index="year",
            columns="model",
            values="mean_accuracy",
            aggfunc="first",
        )
        pivot = pivot.reset_index()
        # 给每一块加一列说明 attack_rate
        pivot.insert(1, "attack_rate", ar)
        blocks.append(pivot)
        # 空行分隔
        blocks.append(pd.DataFrame([[None] * pivot.shape[1]], columns=pivot.columns))

    if blocks:
        df_wide = pd.concat(blocks, ignore_index=True)
    else:
        df_wide = pd.DataFrame()

    wide_path = RESULTS_DIR / "year_attack_summary_wide.csv"
    df_wide.to_csv(wide_path, index=False)


def main() -> None:
    df = load_fig5_results()
    df_long = summarize_by_year_and_attack(df)
    save_long_and_wide(df_long)
    print("已生成：")
    print(f"  - {RESULTS_DIR / 'year_attack_summary_long.csv'}")
    print(f"  - {RESULTS_DIR / 'year_attack_summary_wide.csv'}")


if __name__ == "__main__":
    main()

