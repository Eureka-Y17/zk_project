# Module4 依赖安装说明

报错原因：当前 Python 环境里缺少 **torch_geometric**，且可能 **scikit-learn** 版本与 Python 3.13 不兼容。

---

## 解决步骤（按顺序执行）

### 1. 安装 PyTorch

先装 PyTorch，再装 PyG：

```bash
# CPU 版本（无显卡或先跑通再说）
pip install torch

# 若有 NVIDIA 显卡，可装 CUDA 版本（以 11.8 为例）
# pip install torch --index-url https://download.pytorch.org/whl/cu118
```

### 2. 安装 PyTorch Geometric（torch_geometric）

```bash
pip install torch_geometric
```

若报错或装不上，可先装依赖再装 PyG：

```bash
# 先装 PyG 的扩展（按你装的 PyTorch 版本选，CPU 用 cpu）
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.5.0+cpu.html

# 再装 PyG
pip install torch_geometric
```

上面链接里的 `torch-2.5.0+cpu` 要和你本机 PyTorch 版本一致，可用下面命令查看：

```bash
python -c "import torch; print(torch.__version__)"
```

若版本是 2.4.0，就把链接里的 `2.5.0` 改成 `2.4.0`。

### 3. 安装/升级 scikit-learn

```bash
pip install --upgrade scikit-learn
```

### 4. 验证是否装全

在项目根目录下执行：

```bash
python -c "import torch; import torch_geometric; import sklearn; print('torch:', torch.__version__); print('PyG:', torch_geometric.__version__); print('sklearn: ok')"
```

无报错且能打出版本号，说明依赖已就绪。

### 5. 再跑 Module4 批量脚本

```bash
cd interbank-main\interbank-main\interbank-main
python run_module4_batch.py --years 2022 --quarters 1 2 --attack_rates 0 0.1 --epochs 200
```

脚本会在开始时自动检查依赖；若仍缺包，会提示需要安装的包和命令。

---

## 若仍报错

- **torch_geometric 安装失败**  
  查看 [PyG 官方安装说明](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)，按你的 **Python 版本** 和 **PyTorch 版本** 选择对应命令。

- **sklearn 报错**  
  确保已升级：`pip install --upgrade scikit-learn`。若仍报错，把完整报错贴出来（含 Traceback）。

- **Python 3.13 兼容性**  
  若某些包暂不支持 3.13，可新建一个 **Python 3.10 或 3.11** 的虚拟环境，在该环境里按上面步骤安装依赖后再跑 Module4。
