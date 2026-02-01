# PSAGNN：代码与论文是否一致——对照说明

## 1. 结论概览

- **本仓库即论文配套实现**：README 明确将 PSAGNN 对应到 TNNLS 2024 论文 *Preferential Selective-Aware Graph Neural Network for Preventing Attacks in Interbank Credit Rating*（Liu, Cheng, Jiang），且引用与作者一致，可认为**当前代码即为该论文的官方/配套实现**。
- **是否“完全一致”需逐项核对**：实现里包含网络结构、节点/边选择策略、损失形式、超参等，这些需与论文中的公式、算法步骤和实验设置逐条对照（见下文清单）。**建议您打开 PDF 按下面条目逐项核对**，确认无遗漏或歧义。

---

## 2. 代码实现摘要（便于和论文对照）

### 2.1 网络结构（`PSAGNN.py`）

- 输入特征先做 **标准化**：`(x - mean) / std`。
- **节点掩码**：对节点做 Bernoulli drop，再按 `num_runs` 复制多份输入。
- **边选择（Selective / Edge drop）**：  
  - 对每条边计算标量分数：`edge_rep = x[i][row] - x[i][col]`，再经 MLP 得到 `edge_score`，做 min-max 归一化。  
  - 用 `torch.multinomial(edge_score, n_reserve, replacement=False)` **按分数采样保留** `n_reserve = ratio * num_edges` 条边（即等价于“丢弃”其余边）。  
  - 注释中保留了一版用 `MultiheadAttention` 的边分数（当前未用）。
- **图卷积**：  
  - 第 1 层：`GCN1`（GCNConv）：`num_feature -> hiddim`。  
  - 中间层：`GCN`（GATConv）：`hiddim -> hiddim`，重复 `hidlayers` 次。  
  - 最后一层：`GCN2`（GCNConv）：`hiddim -> num_label`。  
  - 激活与正则：ReLU + Dropout。
- 输出：每个 run 一个 `log_softmax`，用于 NLL loss。

请对照论文中的 **模型结构图、公式（如 GCN/GAT 层数、维度）** 是否一致。

### 2.2 训练策略（`model.py`）

- **三阶段节点 drop**（仅训练集节点）：  
  1. **前一半 epoch**：节点 mask 为 **Bernoulli(p)** 随机 drop。  
  2. **中间阶段**：沿用上一轮保存的 `drop_all` 中的 mask，做多 run。  
  3. **后一半 epoch**：引入 **Preferential 选择**：  
     - 用“边平滑”得到的节点集合（`drop_smooth`）与 **度+标签** 的偏好（`drop_perfer`）结合：  
       `deplusy = (minmax_de + minmax_y)/2`，按 `deplusy` 取最小的 `p*4548` 个节点作为待 drop 的偏好集合；  
     - 再与上一轮的 drop、Bernoulli 混合得到当前多 run 的 mask。
- **损失**：  
  - 主损失：**NLL**（可选 `weight=class_weight`）。  
  - 附加项：  
    - **smooth_feat**：保留边上两端点标签差的平方均值 `(1/2)*(y_u - y_v)^2`。  
    - **bm**：各类别特征与类内均值的 L1 距离之和，归一化。  
    - **alpha**：power-law 拟合节点度得到的指数。  
  - 组合形式：  
    `loss = (loss_nll + a*smooth_feat + b*bm + c*alpha) / (1+a+b+c)`  
  其中 `a,b,c` 对应参数 `--a`, `--b`, `--c`（默认 0.6, 0.3, 0.1）。
- **多 run**：对 `num_runs` 个 drop 的 forward 分别算 NLL，**取使 NLL 最小的那个 run 的 mask 和边** 用于更新，并写入 `drop_all` 供下一轮使用。

请对照论文中的 **Algorithm、Loss 公式（含平滑项、幂律项、权重 a,b,c）以及“preferential selection”的具体定义**。

### 2.3 与 SAGNN 的差异（帮助区分“论文里的 PSAGNN”）

- **SAGNN**（IJCAI 2023 SA-GNN 的代码实现）：  
  - 只有 **Bernoulli 节点 drop**，没有“preferential”的度+标签选择，也没有 power-law。  
  - **没有边 drop**（没有按 edge score 保留/丢弃边）。  
  - 损失为 `alpha*loss + beta*smooth_feat + gamma*bm`，**没有** `(1+a+b+c)` 归一化，也**没有** power-law 项。
- **PSAGNN**（当前实现）：  
  - 有 **preferential 节点选择**（后一半 epoch）和 **边 drop**（按 MLP 分数保留部分边）。  
  - 损失多出 **power-law 项** 和分母归一化。

论文若对“Preferential”和“Selective”有明确定义，可据此判断与实现是否一致。

---

## 3. 建议在论文中核对的条目

| 序号 | 内容 | 代码位置/默认值 | 建议在论文中核对 |
|------|------|------------------|------------------|
| 1 | 网络层结构与维度（GCN1 → GAT×L → GCN2） | `PSAGNN.py`，`hidlayers` 默认 1 | 模型图、公式 |
| 2 | 边 drop 方式：按 score 保留 vs 丢弃、采样方式 | `PSAGNN.py`：multinomial 保留 `ratio*|E|` 条边 | Algorithm / Selective 部分 |
| 3 | 节点“preferential”定义（度、标签、幂律等） | `model.py`：deplusy、argpartition、drop_perfer | Algorithm / Preferential 部分 |
| 4 | 总损失形式：L_nll + a·L_smooth + b·L_bm + c·α 及归一化 | `model.py`，`(loss+...)/(1+a+b+c)` | Loss 公式、超参 a,b,c |
| 5 | 超参数 a, b, c, p, num_runs, epochs | `train.py` 默认：0.6, 0.3, 0.1, 0.5, 20, 1000 | 实验设置、表格或附录 |
| 6 | 训练/测试划分（比例、是否按时序） | `utils.py`：前 4548 训练、后 4548 测试 | 数据划分说明 |
| 7 | 是否使用类别权重、评估指标 | `train.py`：`--use_class_weight` 可选；评估为 accuracy + macro F1 | 实验设置、指标定义 |

---

## 4. 如何自行核对

1. **打开论文 PDF**：*Preferential Selective-Aware Graph Neural Network for Preventing Attacks in Interbank Credit Rating*（TNNLS 2024）。
2. **按上表逐项对照**：找到模型结构、Algorithm 1/2、Loss 公式、实验设置等段落，与 `PSAGNN.py`、`model.py`、`train.py`、`utils.py` 中的实现对比。
3. **重点看**：  
   - “Preferential”是否对应“度+标签”的节点选择；  
   - “Selective”是否对应“按边分数保留部分边”；  
   - 损失是否包含 NLL + 平滑 + bm + 幂律及归一化。
4. 若某处与论文不一致，可记下论文中的公式/描述和代码中的对应位置，便于后续改代码或与作者确认。

---

## 5. 简短结论

- **代码与论文的关系**：当前仓库的 PSAGNN 实现**就是该 TNNLS 2024 论文的配套代码**，整体设计（Selective edge drop、Preferential 节点选择、损失中的平滑与幂律）与论文标题和 README 描述一致。  
- **是否“完全一样”**：需要您用 PDF 按第 3 节的条目逐项核对；尤其是损失形式、preferential/selective 的具体定义和超参数，以确认没有实现细节或实验设置上的出入。  
- 若发现某条与论文不符，可以把论文中的表述和代码片段贴出来，再一起改到与论文一致或标注为有意差异。
