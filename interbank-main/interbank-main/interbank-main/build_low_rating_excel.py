"""
汇总「攻击率=0」时各模型在低评级（C 与 D，即 Label 2 与 3）上的准确率、召回率、F1，
生成 Excel 表。数据来自已有 classification_report_*.txt；无报告的模型（HFTCRNet、DPTAP、Module4 的 C+D）填待补充。
"""
import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
OUT_EXCEL = RESULTS_DIR / "低评级CD_准确率召回率F1_攻击率0.xlsx"

# Label 2 = 评级3(C), Label 3 = 评级4(D)
CLASS_C, CLASS_D = 2, 3
MODELS_ORDER = ["GCN", "GAT", "TGAR", "HFTCRNet", "DPTAP", "Module4"]


def parse_classification_report(text: str) -> list[dict]:
    """解析 sklearn classification_report 格式，返回每块的 {model, epochs, class_metrics}。"""
    blocks = []
    # 按 "Model epochs N" 分块（split 时捕获组只得到 \w+，epochs 在下一段首行）
    parts = re.split(r"\n(?=(\w+)\s+epochs\s+\d+)", text)
    for i in range(1, len(parts), 2):
        model_name = parts[i].strip()
        body = parts[i + 1] if i + 1 < len(parts) else ""
        # 分块后 body 以 "ModelName epochs N\n" 开头（lookahead 不消耗字符）
        em = re.match(r"\w+\s+epochs\s+(\d+)\s*\n", body)
        epochs = int(em.group(1)) if em else 0
        class_metrics = {}
        for line in body.splitlines():
            line = line.strip()
            tokens = line.split()
            if len(tokens) >= 5 and tokens[0].isdigit():
                cls = int(tokens[0])
                try:
                    precision, recall, f1 = float(tokens[1]), float(tokens[2]), float(tokens[3])
                    support = int(tokens[4])
                    class_metrics[cls] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
                except (ValueError, IndexError):
                    continue
        if class_metrics:
            blocks.append({"model": model_name, "epochs": epochs, "class_metrics": class_metrics})
    return blocks


def low_rating_metrics(class_metrics: dict) -> dict:
    """从 class_metrics 中取 class 2 和 3，计算 C+D 综合准确率、召回率、F1。"""
    c = class_metrics.get(CLASS_C, {})
    d = class_metrics.get(CLASS_D, {})
    r2, f2, s2 = c.get("recall", 0), c.get("f1", 0), c.get("support", 0)
    r3, f3, s3 = d.get("recall", 0), d.get("f1", 0), d.get("support", 0)
    support_total = s2 + s3
    if support_total == 0:
        return {"accuracy": None, "recall": None, "f1": None}
    # 低评级准确率 = 在真实 C+D 样本上的正确率 = (TP2+TP3)/(support2+support3)
    low_acc = (r2 * s2 + r3 * s3) / support_total
    low_recall = (r2 + r3) / 2.0
    low_f1 = (f2 + f3) / 2.0
    return {"accuracy": low_acc, "recall": low_recall, "f1": low_f1}


def main():
    rows = []
    # 解析所有 classification_report_*.txt（仅攻击率 0 的报告中才有我们需要的结构）
    for path in sorted(RESULTS_DIR.glob("classification_report_*.txt")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        blocks = parse_classification_report(text)
        # 每个 model 取 epochs=200 的最后一组（若有多组）
        seen = {}
        for b in blocks:
            if b["model"] not in MODELS_ORDER:
                continue
            key = b["model"]
            if b["epochs"] != 200:
                continue
            seen[key] = low_rating_metrics(b["class_metrics"])

        for model in ["GCN", "GAT", "TGAR"]:
            if model in seen and seen[model]["accuracy"] is not None:
                rows.append({
                    "模型": model,
                    "低评级(C+D)准确率": round(seen[model]["accuracy"], 4),
                    "低评级(C+D)召回率": round(seen[model]["recall"], 4),
                    "低评级(C+D)F1分数": round(seen[model]["f1"], 4),
                    "数据来源": path.name,
                })

    # 去重：同一模型保留最后一次出现（同一文件内可能多块）
    if rows:
        df_parsed = pd.DataFrame(rows).drop_duplicates(subset=["模型"], keep="last")
    else:
        df_parsed = pd.DataFrame(columns=["模型", "低评级(C+D)准确率", "低评级(C+D)召回率", "低评级(C+D)F1分数", "数据来源"])

    # 按 MODELS_ORDER 建表，缺的填 "待补充"
    out_rows = []
    for model in MODELS_ORDER:
        r = df_parsed[df_parsed["模型"] == model]
        if not r.empty:
            out_rows.append({
                "模型": model,
                "低评级(C+D)准确率": r.iloc[0]["低评级(C+D)准确率"],
                "低评级(C+D)召回率": r.iloc[0]["低评级(C+D)召回率"],
                "低评级(C+D)F1分数": r.iloc[0]["低评级(C+D)F1分数"],
            })
        else:
            out_rows.append({
                "模型": model,
                "低评级(C+D)准确率": "待补充",
                "低评级(C+D)召回率": "待补充",
                "低评级(C+D)F1分数": "待补充",
            })

    df = pd.DataFrame(out_rows)

    # 从 module4_results 取 attack_rate=0 的指标：低评级(C+D) 若有则填表，并填整体准确率/macro_F1 参考
    module4_csv = RESULTS_DIR / "module4_results.csv"
    if module4_csv.exists():
        try:
            m4 = pd.read_csv(module4_csv)
            m4_0 = m4[(m4["attack_rate"] == 0) | (m4["attack_rate"] == 0.0)]
            if not m4_0.empty:
                acc_avg = m4_0["accuracy"].mean()
                f1_avg = m4_0["macro_f1"].mean() if "macro_f1" in m4_0.columns else None
                idx = next((i for i, r in enumerate(out_rows) if r["模型"] == "Module4"), None)
                if idx is not None:
                    df.loc[idx, "整体准确率(参考)"] = round(float(acc_avg), 4)
                    if f1_avg is not None:
                        df.loc[idx, "macro_F1(参考)"] = round(float(f1_avg), 4)
                    # Module4 低评级：若 CSV 有 low_rating_* 列且存在有效值，则填入
                    for col, m4_col in [
                        ("低评级(C+D)准确率", "low_rating_accuracy"),
                        ("低评级(C+D)召回率", "low_rating_recall"),
                        ("低评级(C+D)F1分数", "low_rating_f1"),
                    ]:
                        if m4_col in m4_0.columns:
                            vals = pd.to_numeric(m4_0[m4_col], errors="coerce").dropna()
                            if len(vals) > 0:
                                df.loc[idx, col] = round(float(vals.mean()), 4)
        except Exception:
            pass

    # 同时写 CSV 备份（与 Excel 列一致）
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "low_rating_CD_attack0.csv", index=False, encoding="utf-8-sig")
    try:
        with pd.ExcelWriter(OUT_EXCEL, engine="openpyxl") as w:
            df.to_excel(w, sheet_name="低评级CD指标", index=False)
            # 说明页
            note = pd.DataFrame([
                ["说明", "攻击率=0；低评级指 C(评级3) 与 D(评级4)，即 Label 2 与 3。"],
                ["", "C+D 准确率 = 在真实 C、D 样本上的正确率；召回率/F1 = 两类宏平均。"],
                ["", "GCN/GAT/TGAR 来自现有 classification_report_*.txt；HFTCRNet/DPTAP/Module4 的 C+D 需运行实验并保存 per-class 报告后补充。"],
            ])
            note.to_excel(w, sheet_name="说明", index=False, header=False)
        print(f"已生成: {OUT_EXCEL}")
    except ImportError:
        OUT_CSV = RESULTS_DIR / "低评级CD_准确率召回率F1_攻击率0.csv"
        df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
        print(f"未安装 openpyxl，已生成 CSV: {OUT_CSV}，请用 Excel 打开后另存为 .xlsx")


if __name__ == "__main__":
    main()
