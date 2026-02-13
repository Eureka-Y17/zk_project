"""
批量运行 Module4，补全「各年份、各攻击率」下的 Module4 准确率，并写入 module4_results.csv。

用法（在项目根目录 interbank-main/interbank-main/interbank-main 下）：
  # 默认：2019-2023 年、Q1-Q4、攻击率 0, 0.05, 0.1, 0.15, 0.2, 0.25
  python run_module4_batch.py --epochs 200

  # 只跑部分：2022 年、Q1 Q2、攻击率 0 和 0.1
  python run_module4_batch.py --years 2022 --quarters 1 2 --attack_rates 0 0.1 --epochs 200

  # 只生成攻击数据，不跑 Module4（便于先准备好 datasets/nodes*、edges*）
  python run_module4_batch.py --attack_only

说明：
- 攻击率 > 0 时，会先检查/生成攻击数据（调用 attack.py），再跑 Module4。
- 结果会追加写入 results/module4_results.csv；每次运行前会自动备份该文件为 module4_results_backup_<时间>.csv。
- 2023 Q4 因数据集中无 rank_next_quarter（无 2024 Q1 标签）会被自动跳过，不跑 6 个攻击率。
- 跑完后执行 extract_and_organize_results.py 可重新整理 year_attack_summary_wide.csv。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def check_module4_dependencies() -> bool:
    """启动前检查 Module4 所需依赖，缺失时打印安装命令并返回 False。"""
    missing = []
    try:
        import torch
    except ImportError:
        missing.append("torch")
    try:
        import torch_geometric
    except ImportError:
        missing.append("torch_geometric")
    try:
        import sklearn
    except ImportError:
        missing.append("scikit-learn")
    if not missing:
        return True
    print("以下依赖未安装或无法导入，请先安装后再运行：")
    for m in missing:
        print(f"  - {m}")
    print("\n推荐安装命令（当前 Python 环境）：")
    print("  pip install torch")
    print("  pip install torch_geometric")
    print("  pip install scikit-learn")
    print("\n若 torch_geometric 安装失败，可尝试：")
    print("  pip install torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.0.0+cpu.html")
    print("  pip install torch_geometric")
    return False


PROJECT_ROOT = Path(__file__).resolve().parent
MODULE4_DIR = PROJECT_ROOT / "module4"
ATTACK_PY = PROJECT_ROOT / "methods" / "credit_rating_under_attack" / "attack_methods" / "attack.py"
MODULE4_SCRIPT = MODULE4_DIR / "module4_rating_prediction.py"

# 默认范围（与 Fig5 实验一致，外加 2018，便于补全早期年份）
DEFAULT_YEARS = [2018, 2019, 2020, 2021, 2022, 2023]
DEFAULT_QUARTERS = [1, 2, 3, 4]
DEFAULT_ATTACK_RATES = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]

# 数据集中缺少 rank_next_quarter 的 (年, 季度)，不跑 Module4 与 attack（避免 KeyError / RuntimeError）
# 2023 Q4 的“下一季度”为 2024 Q1，数据集中无该列，故跳过
SKIP_YEAR_QUARTER = [(2023, 4)]
RESULTS_DIR = PROJECT_ROOT / "results"
MODULE4_CSV = RESULTS_DIR / "module4_results.csv"


def quarters_needed_for(year: int, quarter: int, num_quarters: int = 3) -> list[tuple[int, int]]:
    """Module4 需要 num_quarters 个季度的数据，返回 (y, q) 列表。"""
    out = []
    for i in range(num_quarters):
        q = quarter - (num_quarters - 1 - i)
        y = year
        while q < 1:
            q += 4
            y -= 1
        while q > 4:
            q -= 4
            y += 1
        out.append((y, q))
    return out


def ensure_attack_data(attack_rate: float, year: int, quarter: int) -> bool:
    """若 attack_rate > 0，确保该季度所需攻击数据存在；缺失则调用 attack.py。返回是否就绪。"""
    if attack_rate <= 0:
        return True
    rate_str = str(attack_rate)
    nodes_dir = PROJECT_ROOT / "datasets" / f"nodes{rate_str}"
    edges_dir = PROJECT_ROOT / "datasets" / f"edges{rate_str}"
    for (y, q) in quarters_needed_for(year, quarter):
        need_nodes = nodes_dir / f"{y}Q{q}.csv"
        need_edges = edges_dir / f"edge_{y}Q{q}.csv"
        if not need_nodes.exists() or not need_edges.exists():
            cmd = [
                sys.executable,
                str(ATTACK_PY),
                "--year", str(y),
                "--Q", str(q),
                "--attack_rate", rate_str,
            ]
            subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True, timeout=300)
    return True


def run_module4(year: int, quarter: int, attack_rate: float, epochs: int) -> bool:
    """运行 Module4，cwd=module4。返回是否成功。"""
    cmd = [
        sys.executable,
        str(MODULE4_SCRIPT),
        "--year", str(year),
        "--quarter", str(quarter),
        "--attack-rate", str(attack_rate),
        "--epochs", str(epochs),
    ]
    ret = subprocess.run(cmd, cwd=str(MODULE4_DIR), timeout=3600)
    return ret.returncode == 0


def main():
    ap = argparse.ArgumentParser(description="批量运行 Module4，补全各年份、各攻击率下的准确率")
    ap.add_argument("--years", type=int, nargs="+", default=DEFAULT_YEARS, help="年份列表")
    ap.add_argument("--quarters", type=int, nargs="+", default=DEFAULT_QUARTERS, help="季度列表")
    ap.add_argument("--attack_rates", type=float, nargs="+", default=DEFAULT_ATTACK_RATES, help="攻击率列表")
    ap.add_argument("--epochs", type=int, default=300, help="训练轮数（默认 300）")
    ap.add_argument("--attack_only", action="store_true", help="仅生成攻击数据，不跑 Module4")
    ap.add_argument("--skip_check", action="store_true", help="跳过依赖检查（不推荐）")
    args = ap.parse_args()

    if not args.attack_only and not args.skip_check:
        if not check_module4_dependencies():
            sys.exit(1)

    # 备份已有结果，避免被覆盖或丢失
    if not args.attack_only and MODULE4_CSV.exists():
        from datetime import datetime
        backup_name = f"module4_results_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        backup_path = RESULTS_DIR / backup_name
        import shutil
        shutil.copy2(MODULE4_CSV, backup_path)
        print(f"已备份已有结果到: {backup_path}")

    tasks = []
    for year in args.years:
        for quarter in args.quarters:
            if (year, quarter) in SKIP_YEAR_QUARTER:
                continue
            for attack_rate in args.attack_rates:
                tasks.append((year, quarter, attack_rate))

    if not tasks:
        print("没有需要运行的任务（可能全部被跳过，如 2023 Q4 已排除）。")
        return

    total = len(tasks)
    for i, (year, quarter, attack_rate) in enumerate(tasks):
        print(f"[{i+1}/{total}] year={year} Q{quarter} attack_rate={attack_rate}")
        if attack_rate > 0:
            ensure_attack_data(attack_rate, year, quarter)
        if not args.attack_only:
            ok = run_module4(year, quarter, attack_rate, args.epochs)
            if not ok:
                print(f"  失败: year={year} Q{quarter} attack_rate={attack_rate}")
    print("完成。请运行 extract_and_organize_results.py 重新整理汇总表。")


if __name__ == "__main__":
    main()
