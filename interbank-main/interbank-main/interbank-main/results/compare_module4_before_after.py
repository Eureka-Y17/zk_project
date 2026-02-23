# -*- coding: utf-8 -*-
"""
对比「修改前」与「修改后」Module4 (Full) 的准确率。

- 修改前：来自 year_attack_summary_wide.csv 的 Module4 列（即你之前画折线图用的年度平均）
- 修改后：从 module4_results.csv 中 model=='Module4' 的条目，按 (year, quarter, attack_rate) 取均值再按年聚合

运行：在 results 目录下执行  python compare_module4_before_after.py
"""
import os
import pandas as pd

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    wide_path = os.path.join(script_dir, "year_attack_summary_wide.csv")
    m4_path = os.path.join(script_dir, "module4_results.csv")

    if not os.path.exists(wide_path):
        print(f"未找到 {wide_path}")
        return
    if not os.path.exists(m4_path):
        print(f"未找到 {m4_path}")
        return

    # 解析 year_attack_summary_wide（按 ## 攻击率: 分段）
    before = {}
    with open(wide_path, "r", encoding="utf-8") as f:
        text = f.read()
    for block in text.split("## 攻击率:")[1:]:  # 跳过开头说明
        lines = [ln.strip() for ln in block.strip().split("\n") if ln.strip()]
        if len(lines) < 2:
            continue
        rate_str = lines[0].strip()  # 如 "0.0" 或 "0.05"
        try:
            ar = float(rate_str)
        except ValueError:
            continue
        header = [x.strip() for x in lines[1].split(",")]
        if "年份" not in header or "Module4" not in header:
            continue
        idx_year = header.index("年份")
        idx_m4 = header.index("Module4")
        for row in lines[2:]:
            cells = [x.strip() for x in row.split(",")]
            if len(cells) <= max(idx_m4, idx_year):
                break
            try:
                y = int(cells[idx_year])
                val = float(cells[idx_m4])
                before[(y, ar)] = val
            except (ValueError, IndexError):
                continue

    # 修改后：从 module4_results 取 model=='Module4'，按 (year, quarter, attack_rate) 均值再按年平均
    df = pd.read_csv(m4_path)
    df = df[df["model"] == "Module4"].copy()
    df["accuracy"] = pd.to_numeric(df["accuracy"], errors="coerce")
    df = df.dropna(subset=["accuracy"])
    after_quarter = df.groupby(["year", "quarter", "attack_rate"], as_index=False)["accuracy"].mean()
    after_year = after_quarter.groupby(["year", "attack_rate"], as_index=False)["accuracy"].mean()

    # 对比
    rates = sorted(after_year["attack_rate"].unique())
    years = sorted(after_year["year"].unique())
    print("Module4 (Full) 年度平均准确率对比（修改前 = 折线图数据，修改后 = 当前 module4_results）\n")
    print(f"{'年份':<6} {'攻击率':<8} {'修改前':<10} {'修改后':<10} {'差异(后-前)':<12}")
    print("-" * 50)
    up, down, same = 0, 0, 0
    for y in years:
        for ar in rates:
            key = (y, ar)
            b = before.get(key)
            row = after_year[(after_year["year"] == y) & (after_year["attack_rate"] == ar)]
            a = float(row["accuracy"].iloc[0]) if len(row) else None
            if b is None and a is None:
                continue
            b = b if b is not None else float("nan")
            a = a if a is not None else float("nan")
            diff = a - b if not (pd.isna(a) or pd.isna(b)) else 0
            if diff > 0.001:
                up += 1
            elif diff < -0.001:
                down += 1
            else:
                same += 1
            print(f"{y:<6} {ar:<8.2%} {b:<10.4f} {a:<10.4f} {diff:+.4f}")
    print("-" * 50)
    print(f"结论: 修改后提升 {up} 格, 下降 {down} 格, 基本持平 {same} 格（按年×攻击率）")
    if up > down:
        print("整体上修改后 Full 准确率有所提升。")
    elif down > up:
        print("整体上修改后 Full 准确率有所下降。")
    else:
        print("整体上修改前后 Full 准确率大致持平。")

if __name__ == "__main__":
    main()
