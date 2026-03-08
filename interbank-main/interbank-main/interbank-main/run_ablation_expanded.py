"""
扩展消融实验：多季度 × 多攻击率 × 四变体 × 多种子

用法（在项目根目录下）：
  # 完整推荐方案：19 季度 × 3 攻击率 × 4 变体 × 3 种子 ≈ 684 次
  python run_ablation_expanded.py

  # 轻量测试（8 季度 × 3 攻击率 × 4 变体 × 2 种子 = 192 次）
  python run_ablation_expanded.py --light

  # 一夜跑（24 次，约 8 小时）
  python run_ablation_expanded.py --overnight

  # 自定义
  python run_ablation_expanded.py --years 2019 2020 --quarters 1 2 3 4 --seeds 2024 42

  # 断点续跑（例如已跑完前 12 次，从第 13 次继续）
  python run_ablation_expanded.py --years 2021 --quarters 1 2 --attack_rates 0.05 0.15 0.25 --seeds 2024 --start_from 13

说明：
- 结果追加到 results/module4_results.csv，与主实验共用。
- 跑完后执行 results/plot_ablation_figures.py 重新生成消融图。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# 复用 run_module4_batch 的逻辑
from run_module4_batch import (
    PROJECT_ROOT,
    MODULE4_DIR,
    RESULTS_DIR,
    MODULE4_CSV,
    SKIP_YEAR_QUARTER,
    check_module4_dependencies,
    ensure_attack_data,
)

# 消融：四变体 (名称, 传给 module4 的额外参数)
ABLATION_CONFIGS = [
    ("full", []),
    ("no_semantic", ["--no-semantic"]),
    ("no_risk", ["--no-risk"]),
    ("no_both", ["--no-semantic", "--no-risk"]),
]

# 默认季度范围（2019-2023，排除 2023Q4）
DEFAULT_YEARS = [2019, 2020, 2021, 2022, 2023]
DEFAULT_QUARTERS = [1, 2, 3, 4]
DEFAULT_ATTACK_RATES = [0.05, 0.15, 0.25]
DEFAULT_SEEDS = [2024, 42, 123]
LIGHT_SEEDS = [2024, 42]  # 轻量模式
# 一夜跑：24 次（3 季度×2 攻击率×4 变体×1 种子），按每次 ~20 分钟约 8 小时
OVERNIGHT_YEARS = [2021]
OVERNIGHT_QUARTERS = [1, 2, 3]
OVERNIGHT_ATTACK_RATES = [0.15, 0.25]
OVERNIGHT_SEEDS = [2024]


MODULE4_SCRIPT = MODULE4_DIR / "module4_rating_prediction.py"


def run_single_ablation(
    year: int,
    quarter: int,
    attack_rate: float,
    config_flags: list[str],
    seed: int,
    epochs: int,
) -> bool:
    """运行单次消融实验。返回是否成功。"""
    cmd = [
        sys.executable,
        str(MODULE4_SCRIPT),
        "--year", str(year),
        "--quarter", str(quarter),
        "--attack-rate", str(attack_rate),
        "--epochs", str(epochs),
        "--seed", str(seed),
    ] + config_flags
    ret = subprocess.run(cmd, cwd=str(MODULE4_DIR), timeout=3600)
    return ret.returncode == 0


def main():
    ap = argparse.ArgumentParser(description="扩展消融实验：多季度 × 多攻击率 × 四变体 × 多种子")
    ap.add_argument("--years", type=int, nargs="+", default=DEFAULT_YEARS, help="年份列表")
    ap.add_argument("--quarters", type=int, nargs="+", default=DEFAULT_QUARTERS, help="季度列表")
    ap.add_argument("--attack_rates", type=float, nargs="+", default=DEFAULT_ATTACK_RATES, help="攻击率列表")
    ap.add_argument("--seeds", type=int, nargs="+", help="随机种子列表（默认 2024 42 123）")
    ap.add_argument("--epochs", type=int, default=250, help="训练轮数")
    ap.add_argument("--light", action="store_true", help="轻量模式：仅 2 个种子，便于快速测试")
    ap.add_argument("--overnight", action="store_true", help="一夜跑：24 次，约 8 小时（按每次 ~20 分钟）")
    ap.add_argument("--skip_check", action="store_true", help="跳过依赖检查")
    ap.add_argument("--start_from", type=int, default=1, help="从第几次开始跑（1-based），用于断点续跑。例如已跑完前12次则填 13")
    args = ap.parse_args()

    if args.overnight:
        args.years = OVERNIGHT_YEARS
        args.quarters = OVERNIGHT_QUARTERS
        args.attack_rates = OVERNIGHT_ATTACK_RATES
        args.seeds = OVERNIGHT_SEEDS

    seeds = args.seeds if args.seeds is not None else (LIGHT_SEEDS if args.light else DEFAULT_SEEDS)

    if not args.skip_check:
        if not check_module4_dependencies():
            sys.exit(1)

    # 备份 CSV
    if MODULE4_CSV.exists():
        from datetime import datetime
        import shutil
        backup_name = f"module4_results_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        shutil.copy2(MODULE4_CSV, RESULTS_DIR / backup_name)
        print(f"已备份: {backup_name}")

    tasks = []
    for year in args.years:
        for quarter in args.quarters:
            if (year, quarter) in SKIP_YEAR_QUARTER:
                continue
            for attack_rate in args.attack_rates:
                for _, flags in ABLATION_CONFIGS:
                    for seed in seeds:
                        tasks.append((year, quarter, attack_rate, flags, seed))

    total_all = len(tasks)
    # 断点续跑：只跑从 start_from 开始的任务（1-based）
    if args.start_from > 1:
        skip = args.start_from - 1
        if skip >= total_all:
            print(f"start_from={args.start_from} 已超过总任务数 {total_all}，无任务可跑。")
            return
        tasks = tasks[skip:]
        print(f"断点续跑：跳过前 {skip} 次，从第 {args.start_from} 次开始，本次共 {len(tasks)} 次（总顺序仍为 {args.start_from}～{total_all}）")
    total = total_all  # 显示用总次数不变
    n_quarters = sum(1 for y in args.years for q in args.quarters if (y, q) not in SKIP_YEAR_QUARTER)
    print(f"共 {total} 次消融实验（{n_quarters} 季度 × {len(args.attack_rates)} 攻击率 × 4 变体 × {len(seeds)} 种子）")
    if args.overnight:
        print("【一夜跑模式】约 24 次、按每次 ~20 分钟约 8 小时。跑完后执行: cd results && python plot_ablation_figures.py")
    print("开始运行...\n")

    task_start = (args.start_from - 1) if args.start_from > 1 else 0  # 用于显示全局序号
    failed = 0
    for i, (year, quarter, attack_rate, flags, seed) in enumerate(tasks):
        cfg_name = next(n for n, f in ABLATION_CONFIGS if f == flags)
        print(f"[{task_start + i + 1}/{total}] {year}Q{quarter} attack={attack_rate} {cfg_name} seed={seed}")
        if attack_rate > 0:
            try:
                ensure_attack_data(attack_rate, year, quarter)
            except Exception as e:
                print(f"  跳过（攻击数据准备失败）: {e}")
                failed += 1
                continue
        ok = run_single_ablation(year, quarter, attack_rate, flags, seed, args.epochs)
        if not ok:
            failed += 1
            print(f"  失败")

    n_run = len(tasks)
    if args.start_from > 1:
        print(f"\n本次（第 {args.start_from}～{total} 次）完成。失败 {failed}/{n_run} 次。")
    else:
        print(f"\n完成。失败 {failed}/{total} 次。")
    print("请运行: cd results && python plot_ablation_figures.py")


if __name__ == "__main__":
    main()
