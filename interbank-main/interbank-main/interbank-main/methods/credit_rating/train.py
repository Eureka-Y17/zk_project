import argparse
import subprocess
import sys
from pathlib import Path

# Training settings
parser = argparse.ArgumentParser()
parser.add_argument('--lr', type=float, default=0.01,
                    help='Initial learning rate.')
parser.add_argument('--hiddim', type=int, default=256,
                    help='Number of hidden units.')
parser.add_argument('--droprate', type=float, default=0.5,
                    help='Dropout rate (1 - keep probability).')
parser.add_argument('--year', type=int, default=2020)
parser.add_argument('--quarter', type=int, default=2)
parser.add_argument('--epochs', type=int,  default=1000, help='Number of epochs to train.')
parser.add_argument('--hidlayers', type=int, default=2, help='hidlayers')
parser.add_argument('--net', type=str, default="GCN",
                    choices=["GCN", "GAT", "TGAR", "PSAGNN", "SAGNN"])
parser.add_argument('--attack-rate', type=float, default=0.0,
                    help='Attack rate; >0 时从 datasets/nodes{attack_rate}/、edges{attack_rate}/ 读攻击数据（GCN/GAT/TGAR/PSAGNN/SAGNN 均生效）')
args = parser.parse_args()

# PSAGNN / SAGNN：转调 credit_rating_under_attack，与 GAT 同一套 CLI（year / quarter / epochs）
if args.net in ("PSAGNN", "SAGNN"):
    root = Path(__file__).resolve().parent.parent.parent
    train_py = root / "methods" / "credit_rating_under_attack" / "methods" / "train.py"
    cmd = [
        sys.executable,
        str(train_py),
        "--method", args.net,
        "--year", str(args.year),
        "--Q", str(args.quarter),
        "--attack_rate", str(args.attack_rate),
        "--epochs", str(args.epochs),
    ]
    subprocess.run(cmd, cwd=str(root))
    sys.exit(0)

import numpy as np
import time
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import MinMaxScaler
from utils import load_data, preprocess
from GCN import GCN
from GAT import GAT
from TGAR import TGAR
import pandas as pd

label_to_index,labels,features,edge_index=load_data(args.year,args.quarter,args.attack_rate)
train_mask,test_mask=preprocess()
# Normalize
scaler = MinMaxScaler()
features = features.numpy()
scaler.fit(features[:int(0.5*features.shape[0])])
features_norm = scaler.transform(features)
features_norm = torch.FloatTensor(features_norm)


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
data = Data(x = features_norm, edge_index = edge_index.t().contiguous(), y = labels).to(device)

# 初始化 GNN 模型
if (args.net == "GCN"):
    gnnnet = GCN(features.shape[1], len(label_to_index), hiddim=args.hiddim, droprate=args.droprate,hidlayers=args.hidlayers,p=1).to(device)
elif (args.net == "GAT"):
    gnnnet = GAT(features.shape[1], len(label_to_index), hiddim=args.hiddim, droprate=args.droprate,hidlayers=args.hidlayers,p=1).to(device)
elif (args.net == "TGAR"):
    # TGAR 的构造函数第一个参数是 batch_size，这里直接使用全部节点数
    gnnnet = TGAR(features.shape[0], features.shape[1], len(label_to_index), hiddim=args.hiddim, droprate=args.droprate,hidlayers=args.hidlayers,p=1,hyper_k=4).to(device)

# 优化器，与各 Model 类中保持一致
optimizer = torch.optim.Adam(gnnnet.parameters(), lr=args.lr, weight_decay=5e-4)

train_mask = train_mask.to(device)
test_mask = test_mask.to(device)
labels = labels.to(device)

best_acc=0.0
report = ""

for epoch in tqdm(range(args.epochs)):
    # full-batch 训练
    gnnnet.train()
    optimizer.zero_grad()
    out = gnnnet(data)  # [N, num_classes]，log_softmax
    loss = F.nll_loss(out[train_mask], labels[train_mask])
    loss.backward()
    optimizer.step()

    # full-batch 评估
    gnnnet.eval()
    with torch.no_grad():
        logits = gnnnet(data)
        pre_all = logits.max(dim=1).indices
        tru_torch = labels[test_mask].cpu()
        pre_torch = pre_all[test_mask].cpu()
        accuracy=accuracy_score(tru_torch, pre_torch)
        if accuracy>best_acc:
            best_acc=accuracy
            report = classification_report(tru_torch, pre_torch, digits=5)
            print(report) 

print_year = args.year
print_quarter = args.quarter

with open('./results/classification_report_' + str(print_year) + "Q" + str(print_quarter) + '.txt', 'a') as f:
    f.write("\n" + str(gnnnet.model_name) + " epochs " + str(args.epochs) + "\n")
    f.write(report)
    f.write("\n")
# with open('./credit_rating_results_TGAR/classification_report_' + str(print_year) + "Q" + str(print_quarter) + '.txt', 'a') as f:
#     f.write("\n" + str(gnnnet.model_name) + " epochs " + str(args.epochs) + "\n")
#     f.write(report)
#     f.write("\n")