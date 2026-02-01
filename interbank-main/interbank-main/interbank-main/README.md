# Interbank
银行间风险与信用评级：数据集与方法

## 概述
准确评估和预测银行信用评级对于健康的金融环境和可持续的经济发展至关重要。
在本仓库中，我们为银行间风险和信用评级的学术研究贡献了优秀的数据集和最先进的方法。
我们将介绍数据集、信用评级方法和信用评级防御方法。

论文源代码实现：

- 信用评级方法：
  - `TGAR`: Transformed Graph Attention for Credit Rating，发表于 [ICIEA 2023](https://ieeexplore.ieee.org/document/10241546)。
  - `SA-GNN`: Preventing Attacks in Interbank Credit Rating with Selective-aware Graph Neural Network，发表于 [IJCAI 2023](https://www.ijcai.org/proceedings/2023/0675.pdf)。
  - `PSAGNN`: Preferential Selective-aware Graph Neural Network for Preventing Attacks in Interbank Credit Rating，发表于 [TNNLS 2024a](https://ieeexplore.ieee.org/document/10815626)。
  - `HFTCRNet`: HFTCRNet: Hierarchical Fusion Transformer for Interbank Credit Rating and Risk Assessment，发表于 [TNNLS 2024b](https://ieeexplore.ieee.org/abstract/document/10729282)。
  - `DPTAP`: Dual Pairwise Pre-training and Prompt-tuning with Aligned Prototypes for Interbank Credit Rating，已被 [WWW 2025]() 接收。

## 目录

- [仓库结构](#仓库结构)
- [数据集](#数据集)
- [方法](#方法)
  - [传染链生成](#传染链生成)
  - [数据攻击](#数据攻击)
  - [训练](#训练)
- [结果](#结果)
- [环境要求](#环境要求)
- [许可证](#许可证)
- [引用](#引用)

## 仓库结构

`datasets/:` 数据集文件；

`methods/:` 银行间信用评级方法的实现；

`models/:` 训练好的银行间信用评级离线模型；

`results/:` 论文中的详细季度结果和图表。

## 数据集

我们收集了从2016年第一季度至2023年第四季度共32个季度的数据，覆盖了全球各类银行。包括的银行类别涵盖商业银行、储蓄银行、合作银行、房地产和抵押银行、投资银行、伊斯兰银行和中央银行。特别是，该数据集包含了2023年金融危机期间的硅谷银行、签名银行、第一共和银行和瑞信集团，以及推测与它们密切相关的银行，以便将来可用于分析此次危机事件。

每个季度都有一个边表（Edge table）和一个特征表（Feature table）。

+ 对于边表，我们使用改进的最小密度方法生成银行间网络。
+ 对于特征表，我们收集了超过300个与各类银行财务相关的特征。经过数据清洗、特征选择、降维和归一化后，最终确定了70个特征。

  + 对于数据评级，我们收集了穆迪等评级机构给出的现有评级，使用机器学习方法拟合现有数据以填补空白，并根据每个季度数据中的相对水平对原始十几个评级进行排序。最后三列分别是信用评级、SRISK比率和SRISK值。信用评级代表下一季度的预测评级标签，分为四个类别。对于HFTCRNet，银行的原始评级被转换为相对等级，使用 ``A``、``B``、``C`` 和 ``D``，以便进一步分析系统性风险。
  + 对于SRISK值和比率，我们从 [vLab](https://vlab.stern.nyu.edu) 收集。

## 方法

### 传染链生成

要为HFTCRNet从特征生成风险传染链，运行

```
cd methods/credit_rating/HFTCRNet
python generate_contagionlist.py
```

### 数据攻击

要对数据进行**攻击**，运行

```
python methods/credit_rating_under_attack/attack_methods/attack.py --year [attack_year] --Q [attack_quarter] --attack_rate [attack_rate]
```

攻击季度是预测季度的前两个季度。

### 训练

要训练 **TGAR** 模型，运行

```
python methods/credit_rating/HFTCRNet/train.py --method [TGAR] --year [predict_year] --quarter [predict_quarter] --epochs [epoch]
```

要训练 **HFTCRNet** 模型，请先配置 ``methods/credit_rating/HFTCRNet/run.sh``，然后使用 ``bash`` 运行 ``methods/credit_rating/HFTCNet/run.sh``。

* 配置 ``methods/credit_rating/HFTCRNet/run.sh``

  ```
  start_year=2018
  start_quarter=1
  end_year=2023
  end_quarter=1
  time_steps=7
  
  CUDA_VISIBLE_DEVICES=0 python train.py ...
  ```

* 使用 ``bash`` 运行 ``methods/credit_rating/HFTCRNet/run.sh``

  ```
  cd methods/credit_rating/HFTCRNet
  bash run.sh
  ```

要训练 **DPTAP** 模型，可以使用以下指令运行季度实验：

``````
python methods/credit_rating/DPTAP/main.py --device=0 --gnn_type='GT' --input_dim=70 --hid_dim=256 --exp_obj=None --update_epochs=300 --tune_epochs=500 --shot_num=100 --lr=0.001 --decay=5e-4 --num_layer=2
``````

* 此超参数设置可以复现论文中的实验结果，季度实验结果将保存在 `methods/credit_rating/DPTAP/results/C1/main/`。对于每个季度，从上季度预训练的GNN模型权重保存在 `methods/credit_rating/DPTAP/pretrained_gnn/`。

* 要运行样本数量、评级类别不平衡和节点连接性不平衡的研究实验，可以更改 `--exp_obj` 设置，并分别配置相应的比率。例如：

  ```
  python methods/credit_rating/DPTAP/main.py --shot_num=200 --exp_obj='shot_num'
  ```

  ```
  python methods/credit_rating/DPTAP/main.py --class_ratios="40 30 20 10" --exp_obj='class_ratios'
  ```

  ```
  python methods/credit_rating/DPTAP/main.py --dense_sparse_ratios="10 90" --exp_obj='dense_sparse_ratios'
  ```



要训练 **SAGNN** 或 **PSAGNN** 模型，运行

```
python methods/credit_rating_under_attack/methods/train.py --method [SAGNN]/[PSAGNN] --year [predict_year] --Q [predict_quarter] --attack_rate [attack_rate] --epochs [epoch]
```

攻击季度是预测季度的前两个季度。


### 结果

不同年份的不同信用评级方法的结果如下：

**准确率**

| Method   | 2023   | 2022   | 2021   | 2020   | 2019   | 2018   |
| -------- | ------ | ------ | ------ | ------ | ------ | ------ |
| GCN      | 0.4721 | 0.6384 | 0.6408 | 0.6211 | 0.5709 | 0.4405 |
| GAT      | 0.4556 | 0.6887 | 0.6891 | 0.6601 | 0.6082 | 0.4987 |
| TGAR     | 0.6197 | 0.7536 | 0.7539 | 0.7112 | 0.6511 | 0.5810 |
| HFTCRNet | 0.5090 | 0.7130 | 0.6935 | 0.6600 | 0.6405 | 0.6563 |
| DPTAP    | 0.7401 | 0.7234 | 0.6745 | 0.6189 | 0.5539 | 0.5320 |
<!-- | SAGNN    | 0.3830 | 0.4385 | 0.4734 | 0.4531 | 0.4295 | 0.3570 |-->
<!-- | PSAGNN   | 0.4048 | 0.4868 | 0.5147 | 0.5603 | 0.5907 | 0.5483 |-->

**宏平均** $F_1$

| Method   | 2023   | 2022   | 2021   | 2020   | 2019   | 2018   |
| -------- | ------ | ------ | ------ | ------ | ------ | ------ |
| GCN      | 0.3857 | 0.5299 | 0.4910 | 0.4871 | 0.4497 | 0.3175 |
| GAT      | 0.4736 | 0.5896 | 0.5371 | 0.5729 | 0.5111 | 0.3444 |
| TGAR     | 0.5865 | 0.6553 | 0.5958 | 0.6206 | 0.5974 | 0.4947 |
| HFTCRNet | 0.5150 | 0.6688 | 0.6193 | 0.6373 | 0.6145 | 0.5930 |
| DPTAP    | -      | -      | -      | -      | -      | -      |
<!-- | SAGNN    | 0.2043 | 0.2056 | 0.2570 | 0.2563 | 0.3396 | 0.2949 |-->
<!-- | PSAGNN   | 0.3148 | 0.3679 | 0.3986 | 0.4564 | 0.4893 | 0.4797 |-->

注意：季度信用评级结果和攻击下的信用评级结果，请参考 ```results/further_results.md```


## 环境要求

```
python                       3.7.16
torch                        1.13.1
torch-cluster                1.6.1
pyg                          2.3.0
torch-scatter                2.1.1
torch-sparse                 0.6.17
tqdm                         4.42.1
scikit-learn                 1.0.2
pandas                       1.2.3
numpy                        1.21.5
powerlaw                     1.3.4
```

要安装所有这些包，请先安装miniconda，然后尝试以下命令：

```
conda install tqdm scikit-learn pandas numpy pyg pytorch-scatter pytorch-sparse pytorch-cluster pytorch-cluster pytorch-spline-conv powerlaw=1.3.4 pytorch=1.13.1 torchvision=0.14.1 torchaudio=0.13.1 pytorch-cuda=11.7 -c pytorch -c nvidia -c pyg
pip install powerlaw==1.3.4
```

## 贡献者 :
<a href="https://github.com/AI4Risk/interbank/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=AI4Risk/interbank" />
</a>



## 许可证

interbank源代码的使用遵循GNU通用公共许可证。
如果您发现任何潜在的违规行为，请联系我们。

## 引用

如果您发现 *Interbank* 对您的研究有用，请考虑引用以下论文：

```
@inproceedings{tang2025Dual,
author = {Tang, Jiehao and Wang, Wenjun and Cheng, Dawei and Zhao, Hui and Jiang, Changjun},
title = {Dual Pairwise Pre-training and Prompt-tuning with Aligned Prototypes for Interbank Credit Rating},
year = {2025},
booktitle = {Proceedings of the ACM Web Conference 2025},
}

@article{liu2024preferential,
  title={Preferential Selective-Aware Graph Neural Network for Preventing Attacks in Interbank Credit Rating},
  author={Liu, Junyi and Cheng, Dawei and Jiang, Changjun},
  journal={IEEE Transactions on Neural Networks and Learning Systems},
  year={2024},
  publisher={IEEE}
}

@article{li2024hftcrnet,
  title={HFTCRNet: Hierarchical Fusion Transformer for Interbank Credit Rating and Risk Assessment},
  author={Li, Jiangtong and Zhou, Ziyuan and Zhang, Jingkai and Cheng, Dawei and Jiang, Changjun},
  journal={IEEE Transactions on Neural Networks and Learning Systems},
  year={2024},
  publisher={IEEE}
}

@inproceedings{liu2023preventing,
    title={Preventing attacks in interbank credit rating with selective-aware graph neural network},
    author={Liu, Junyi and Cheng, Dawei and Jiang, Changjun},
    booktitle={Proceedings of the Thirty-Second International Joint Conference on Artificial Intelligence},
    pages={6085--6093},
    year={2023}
}

@inproceedings{liu2023transformed,
    title={Transformed Graph Attention for Credit Rating},
    author={Liu, Charles Z. and Xiang, Sheng and Cheng, Dawei and Liu, Junyi and Zhang, Ying and Qin, Lu},
    booktitle={2023 IEEE 18th Conference on Industrial Electronics and Applications (ICIEA)},
    pages={1011-1016},
    year={2023}
}
```

