# 运行 TGAR 各年份各攻击率并更新宽表

## 1. 运行 TGAR 实验（只跑 TGAR，2019–2023 年、4 季度、6 个攻击率）

在项目根目录 **interbank-main/interbank-main/interbank-main** 下执行：

```powershell
cd "C:\Users\38240\Desktop\zk_project\interbank-main\interbank-main\interbank-main"

python run_fig5_experiment.py --years 2019 2020 2021 2022 2023 --quarters 1 2 3 4 --attack_rates 0 0.05 0.1 0.15 0.2 0.25 --models TGAR --epochs 200
```

- **说明**：会依次跑 5 年 × 4 季度 × 6 攻击率 = 120 个 TGAR 任务（默认会跳过 `fig5_results.csv` 里已有的记录）。
- **结果写入**：`results/fig5_results.csv`（每次成功跑完一个任务会追加/更新该文件）。
- **注意**：若 2023 Q4 因缺少下一季度标签报错，可忽略该任务；其余任务完成后即可做步骤 2。

## 2. 用新结果更新宽表

TGAR 跑完后，执行：

```powershell
python extract_and_organize_results.py
```

- 会从 `fig5_results.csv`、`module4_results.csv`、`further_results.md`、`paper_fig5_supplement.csv` 等重新汇总。
- 生成的 **`results/year_attack_summary_wide.csv`** 会包含 TGAR 在各年、各攻击率下的平均准确率（3 位小数），且**只含 2019–2023 年**（已自动排除 2018）。

## 3. 可选：只跑部分年份或攻击率

例如只跑 2021、2022 年，攻击率 0 和 0.1：

```powershell
python run_fig5_experiment.py --years 2021 2022 --attack_rates 0 0.1 --models TGAR --epochs 200
```

再运行一次 `extract_and_organize_results.py` 即可更新宽表。
