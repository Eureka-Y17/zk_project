"""
与 PSAGNN 对比：同一年季度下，跑模块四与 PSAGNN，输出 Accuracy / macro F1 对比表。

用法（在 module4 目录下）：
  cd module4
  python run_compare_psagnn.py --year 2022 --quarter 1

也可在项目根目录运行：
  python module4/run_compare_psagnn.py --year 2022 --quarter 1

说明：
- 模块四：python module4_rating_prediction.py（cwd=module4）或 -m module4.module4_rating_prediction（cwd=项目根）
- PSAGNN：python methods/credit_rating_under_attack/methods/train.py --method PSAGNN（cwd=项目根）
- attack_rate=0（无攻击），相同 year、quarter

若 PSAGNN 报错 NeighborLoader 需 pyg-lib/torch-sparse，请先安装其一再跑。
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

_script_dir = Path(__file__).resolve().parent
# 脚本在 module4 内时，项目根为上一级；否则为脚本所在目录
PROJECT_ROOT = _script_dir.parent if _script_dir.name == "module4" else _script_dir
MODULE4_DIR = PROJECT_ROOT / "module4"


def _run_module4(year: int, quarter: int, epochs: int = 200) -> dict:
    # 直接跑 module4_rating_prediction.py，cwd=module4（与你 cd module4 再 python 的方式一致）
    script = MODULE4_DIR / "module4_rating_prediction.py"
    cmd = [
        sys.executable,
        str(script),
        "--year",
        str(year),
        "--quarter",
        str(quarter),
        "--epochs",
        str(epochs),
    ]
    try:
        out = subprocess.run(
            cmd,
            cwd=str(MODULE4_DIR),
            capture_output=True,
            text=True,
            timeout=3600,
        )
        stdout = (out.stdout or "") + (out.stderr or "")
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "timeout", "accuracy": None, "macro_f1": None}
    except Exception as e:
        return {"ok": False, "error": str(e), "accuracy": None, "macro_f1": None}

    acc, macro_f1 = None, None
    for line in stdout.splitlines():
        m = re.search(r"Accuracy:\s*([\d.]+)", line, re.I)
        if m:
            acc = float(m.group(1))
        m = re.search(r"macro avg\s+[\d.]+\s+[\d.]+\s+([\d.]+)", line)
        if m:
            macro_f1 = float(m.group(1))

    return {
        "ok": out.returncode == 0 and acc is not None,
        "error": None if out.returncode == 0 else (stdout[-2000:] if len(stdout) > 2000 else stdout),
        "accuracy": acc,
        "macro_f1": macro_f1,
    }


def _run_psagnn(year: int, quarter: int, attack_rate: float = 0.0, epochs: int = 200) -> dict:
    train_py = PROJECT_ROOT / "methods" / "credit_rating_under_attack" / "methods" / "train.py"
    cmd = [
        sys.executable,
        str(train_py),
        "--method",
        "PSAGNN",
        "--year",
        str(year),
        "--Q",
        str(quarter),
        "--attack_rate",
        str(attack_rate),
        "--epochs",
        str(epochs),
    ]
    try:
        out = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=3600,
        )
        stdout = (out.stdout or "") + (out.stderr or "")
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "timeout", "accuracy": None}
    except Exception as e:
        return {"ok": False, "error": str(e), "accuracy": None}

    # 最后一行为 print(best_acc)
    acc = None
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if re.match(r"^[\d.]+$", line):
            v = float(line)
            if 0 <= v <= 1:
                acc = v
                break

    return {
        "ok": out.returncode == 0 and acc is not None,
        "error": None if out.returncode == 0 else (stdout[-2000:] if len(stdout) > 2000 else stdout),
        "accuracy": acc,
    }


def main():
    ap = argparse.ArgumentParser(description="模块四 vs PSAGNN 对比")
    ap.add_argument("--year", type=int, default=2022)
    ap.add_argument("--quarter", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--attack-rate", type=float, default=0.0, help="PSAGNN 攻击率，0 表示无攻击")
    args = ap.parse_args()

    print(f"年份={args.year} 季度={args.quarter}  epochs={args.epochs}  PSAGNN attack_rate={args.attack_rate}")
    print()

    print("运行模块四...")
    m4 = _run_module4(args.year, args.quarter, args.epochs)
    if m4["ok"]:
        print(f"  模块四 Accuracy: {m4['accuracy']:.4f}  macro F1: {m4['macro_f1']:.4f}" if m4['macro_f1'] is not None else f"  模块四 Accuracy: {m4['accuracy']:.4f}")
    else:
        print(f"  模块四 失败: {m4['error']}")
    print()

    print("运行 PSAGNN...")
    ps = _run_psagnn(args.year, args.quarter, args.attack_rate, args.epochs)
    if ps["ok"]:
        print(f"  PSAGNN Accuracy: {ps['accuracy']:.4f}")
    else:
        print(f"  PSAGNN 失败: {ps['error']}")
        if ps["error"]:
            err = ps["error"]
            if "pyg-lib" in err or "torch-sparse" in err or "NeighborSampler" in err:
                print("  提示: PSAGNN 依赖 NeighborLoader，需安装 pyg-lib 或 torch-sparse。")
            elif "powerlaw" in err or "No module named 'powerlaw'" in err:
                print("  提示: PSAGNN 依赖 powerlaw，请先运行: pip install powerlaw")
    print()

    print("对比结果")
    print("-" * 50)
    print(f"  {'模型':<20} {'Accuracy':<12} {'macro F1':<12}")
    print(f"  {'-'*18} {'-'*10} {'-'*10}")
    if m4["ok"]:
        m4_f1 = f"{m4['macro_f1']:.4f}" if m4["macro_f1"] is not None else "-"
        print(f"  {'Module4':<20} {m4['accuracy']:.4f}       {m4_f1}")
    else:
        print(f"  {'Module4':<20} {'FAIL':<12} {'-':<12}")
    if ps["ok"]:
        print(f"  {'PSAGNN':<20} {ps['accuracy']:.4f}       {'-':<12}")
    else:
        print(f"  {'PSAGNN':<20} {'FAIL':<12} {'-':<12}")
    print("-" * 50)


if __name__ == "__main__":
    main()
