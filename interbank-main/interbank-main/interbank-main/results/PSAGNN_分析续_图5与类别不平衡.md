# PSAGNN 分析续：图 5 与类别不平衡

## 1. 图 5 与当前结果对照

- **图 5**：论文中 PSAGNN 在 2019–2023 年、攻击率 0%–25% 下的 **整体准确率（Accuracy）** 曲线。
- **当前记录**（`psagnn_results.csv`）：
  - 2022Q1, attack_rate=0.0: Accuracy=0.568, macro_f1=0.378
  - 2022Q1, attack_rate=0.1: Accuracy=0.558, macro_f1=0.363
- **论文表格**（`further_results.md`）中 PSAGNN-0.10 在 2022Q1：Accuracy=**0.6467**, Macro F1=**0.4184**。

当前复现的 2022Q1、10% 攻击率下准确率（~55.8%）低于表格值（~64.7%），可能原因包括：随机种子/多次运行取平均、训练轮数、以及**数据加载修复**后两个季度都使用受攻击数据，与论文实现细节是否完全一致需对照原文。

图 5 只给出**整体准确率**，**没有各类别的 Precision/Recall/F1**，因此无法从图中判断 Label 2、Label 3 的召回是否合理。

---

## 2. 数据加载与划分（当前实现）

- **数据加载**（`methods/credit_rating_under_attack/methods/utils.py`）：  
  `attack_rate > 0` 时，两个季度均从 `nodes{attack_rate}/`、`edges{attack_rate}/` 读取，已与 `credit_rating/utils.py` 对齐，**修复了“第二季度误用干净数据”的问题**。
- **训练/测试划分**（`utils.preprocess()`）：  
  固定前 4548 个节点为训练、后 4548 个为测试（共 9096），**与论文是否一致需看论文中 train/test 的划分方式**。

---

## 3. 类别不平衡（核心问题）

从 `classification_report_2022Q1.txt` 可见，测试集上各类别样本量大致为：

| Label | 对应评级 | support（约） | 说明     |
|-------|----------|--------------|----------|
| 0     | 1        | 1203         | 较多     |
| 1     | 2        | 1993         | 最多     |
| 2     | 3        | **308**      | **最少** |
| 3     | 4        | 1044         | 较多     |

多个 baseline（GCN、GAT、TGAR）在 **Label 2** 上 recall 为 0 或极低，说明**少数类（尤其是 Rating 3）难以被学到**。  
PSAGNN 的损失目前是 **`F.nll_loss(out, batch.y)`，未使用类别权重**，少数类在梯度中的贡献小，容易导致 Label 2/3 的召回和 F1 偏低。

---

## 4. 建议的后续步骤

1. **确认运行环境与命令**  
   - 在**项目根目录**执行（保证 `datasets/` 可被找到）：  
     ```bash
     python methods/credit_rating_under_attack/methods/train.py --method PSAGNN --year 2022 --Q 1 --attack_rate 0.1 --epochs 1000
     ```  
   - 观察终端输出的 **Classification report**，重点看 Label 2、Label 3 的 precision/recall/F1。

2. **启用类别权重（可选）**  
   - 若修复数据后 Label 2、Label 3 的 recall/F1 仍很低，可在训练中增加 **class_weight**：  
     - 根据训练集类别分布计算权重（如 `sklearn.utils.class_weight.compute_class_weight('balanced', ...)`），  
     - 在 `model.py` 的 `F.nll_loss` 中传入 `weight=class_weight`。  
   - 训练脚本已支持 `--use_class_weight`，需要时加上该参数重新训练并对比 macro F1 与各类别指标。

3. **与论文设置对齐**  
   - 查阅论文中关于 **train/test 划分、是否多 run 取平均、epoch 数** 的表述；  
   - 若论文按时间或随机划分，可考虑在复现时改为相同策略，再对比图 5 和表格中的数值。

4. **诊断标签分布**  
   - 训练脚本在加载数据后会打印**训练集/测试集**上各类别数量，便于确认训练集中 Label 2、Label 3 是否过少，以及是否与测试集分布一致。

---

## 5. 小结

- 图 5 仅反映**整体准确率**，与当前 ~55.8% 在量级上可对比，但论文表格 2022Q1、0.10 攻击率下为 ~64.7%，存在差距，需从数据划分、随机种子、训练轮数等方面进一步对齐。
- **少数类（Label 2/3）召回与 F1 低**是当前主要问题；数据加载已修复，下一步建议：  
  - 重跑并记录完整 classification report；  
  - 视情况开启类别权重并对比 macro F1 与各类别指标；  
  - 根据论文补充划分与实验设置说明，便于完全复现图 5 与表格。
