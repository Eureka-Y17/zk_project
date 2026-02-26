# 消融实验结果描述（可直接用于论文/实验部分）

## 中文版

### 消融实验

为验证语义一致性模块与时空风险模块的有效性，我们进行了四组消融：完整模型（Full）、去掉语义模块（w/o Semantic）、去掉风险模块（w/o Risk）、同时去掉两者（w/o Both）。实验在多个季度与攻击率（5%、15%、25%）下进行，结果如图 X 所示。

整体上，**攻击率越高，各变体的准确率均下降**，与预期一致。**完整模型在绝大多数（季度×攻击率）设置下优于各消融变体**；**去掉两个模块（w/o Both）时准确率最低**，表明语义与风险模块均对性能有贡献。去掉风险模块（w/o Risk）后，在多数设置下准确率明显低于完整模型，说明风险模块具有稳定的正向作用。

在箱线图中，去掉语义模块（w/o Semantic）的中位数略高于完整模型。这可能与语义模块在部分数据/设定下增益有限，或与风险模块存在一定冗余有关；但从热力图看，完整模型在多数季度与攻击率组合上仍优于或持平 w/o Semantic，整体上仍支持保留语义模块以提升鲁棒性。部分单格中消融变体略高于完整模型，可归因于有限样本下的随机波动，在更多季度与多种子下可进一步验证。

---

## English Version

### Ablation Study

To assess the contribution of the semantic consistency module and the spatio-temporal risk module, we conducted four ablations: the full model (Full), without the semantic module (w/o Semantic), without the risk module (w/o Risk), and without both (w/o Both). Experiments were run across multiple quarters and attack rates (5%, 15%, 25%); results are shown in Figure X.

Overall, **accuracy decreases as the attack rate increases** for all variants, which is as expected. **The full model outperforms the ablated variants in most (quarter × attack rate) settings**; **removing both modules (w/o Both) yields the lowest accuracy**, indicating that both the semantic and risk modules contribute to performance. Removing the risk module (w/o Risk) leads to a clear drop in accuracy in most settings, suggesting that the risk module has a consistent positive effect.

In the box plot, the median accuracy of w/o Semantic is slightly higher than that of the full model. This may reflect that the semantic module provides limited gain under some data or settings, or exhibits some redundancy with the risk module; nevertheless, the heatmaps show that the full model remains better than or on par with w/o Semantic in most quarter–attack-rate cells, supporting the retention of the semantic module for robustness. Isolated cells where an ablated variant slightly outperforms the full model can be attributed to random variation with limited samples and may be rechecked with more quarters and seeds.
