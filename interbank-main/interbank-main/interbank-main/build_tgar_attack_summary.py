"""
根据 Fig.5 实验结果，把 TGAR 在全部攻击率（0%, 5%, 10%, 15%, 20%, 25%）下、
2019–2023 年的准确率单独整理到 CSV：含季度明细 + 按年汇总（每年各攻击率平均准确率）。

用法（在项目根目录 interbank-main/interbank-main/interbank-main 下）：
  python build_tgar_attack_summary.py

要求：
- 先运行过 run_fig5_experiment.py（TGAR、全部攻击率），生成/更新 results/fig5_results.csv 。
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIG5_CSV = RESULTS_DIR / "fig5_results.csv"
# 季度明细：所有攻击率、所有季度
OUT_DETAIL_CSV = RESULTS_DIR / "TGAR_attack_all_2019_2023.csv"
# 按年汇总：每年一行，列为各攻击率下的平均准确率
OUT_YEARLY_CSV = RESULTS_DIR / "TGAR_yearly_accuracy_by_attack_rate.csv"

ATTACK_RATES = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]


def main() -> None:
    if not FIG5_CSV.exists():
        raise FileNotFoundError(
            f"{FIG5_CSV} 不存在，请先运行 run_fig5_experiment.py 生成 Fig.5 实验结果。"
        )

    df = pd.read_csv(FIG5_CSV)

    # 只要 TGAR，2019–2023 年，全部攻击率
    mask = (
        (df["model"] == "TGAR")
        & (df["year"].between(2019, 2023))
        & (df["attack_rate"].isin(ATTACK_RATES))
    )
    sub = df.loc[mask].copy()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not sub.empty:
        sub = sub.sort_values(["year", "quarter", "attack_rate"]).reset_index(drop=True)
        sub.to_csv(OUT_DETAIL_CSV, index=False, encoding="utf-8-sig")
        print(f"已生成 TGAR 季度明细：{OUT_DETAIL_CSV}")

        # 按年汇总：每年、每个攻击率取该年各季度准确率均值
        yearly = (
            sub.groupby(["year", "attack_rate"], as_index=False)["accuracy"]
            .mean()
            .round(4)
        )
        pivot = yearly.pivot(index="year", columns="attack_rate", values="accuracy")
        pivot = pivot.reindex(columns=ATTACK_RATES)
        pivot.columns = [f"accuracy_{int(ar*100) if ar!=0 else 0}%" for ar in pivot.columns]
        pivot = pivot.reset_index()
        pivot.to_csv(OUT_YEARLY_CSV, index=False, encoding="utf-8-sig")
        print(f"已生成 TGAR 每年准确率（按攻击率）：{OUT_YEARLY_CSV}")
    else:
        print("未找到 TGAR 2019–2023 数据，请先运行 run_fig5_experiment.py --models TGAR --years 2019 2020 2021 2022 2023。")


if __name__ == "__main__":
    main()

