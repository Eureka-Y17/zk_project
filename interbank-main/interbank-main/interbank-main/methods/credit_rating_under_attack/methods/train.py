import numpy as np
import time
import argparse
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, f1_score, recall_score, classification_report
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils.class_weight import compute_class_weight
from utils import load_data, preprocess 
from PSAGNN import PSAGNNNet
from SAGNN import SAGNNNet
from model import Model
import pandas as pd
import os
import csv
from pathlib import Path


def _build_subgraph_batch(data, node_indices, device):
    """不用 NeighborLoader，手动构建子图 batch，避免 pyg-lib/torch-sparse 依赖。"""
    ni = node_indices.cpu().numpy()
    node_set = set(ni.tolist())
    ei = data.edge_index.cpu().numpy()
    src, dst = ei[0], ei[1]
    ok = np.isin(src, ni) & np.isin(dst, ni)
    keep = np.flatnonzero(ok)
    src, dst = src[keep], dst[keep]
    glo2loc = {int(k): i for i, k in enumerate(ni.tolist())}
    loc_src = np.array([glo2loc[a] for a in src])
    loc_dst = np.array([glo2loc[b] for b in dst])
    edge_index = torch.LongTensor(np.stack([loc_src, loc_dst])).to(device)
    batch = Data(
        x=data.x[node_indices].to(device),
        edge_index=edge_index,
        y=data.y[node_indices].to(device),
        n_id=node_indices.to(device),
    )
    return batch

# Training settings
parser = argparse.ArgumentParser()
parser.add_argument('--lr', type=float, default=0.01,
                    help='Initial learning rate.')
parser.add_argument('--hiddim', type=int, default=256,
                    help='Number of hidden units.')
parser.add_argument('--droprate', type=float, default=0.5,
                    help='Dropout rate (1 - keep probability).')
parser.add_argument('--year', type=int, default=2023,
        choices=[2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022,2023], help='year')
parser.add_argument('--Q', type=int, default=1,
        choices=[1,2,3,4], help='Quarter')
parser.add_argument('--method', type=str, default="PSAGNN",
        choices=["PSAGNN","SAGNN"], help='method')
parser.add_argument('--attack_rate', type=float, default=0.25, help="noise ptb_rate")
parser.add_argument('--epochs', type=int,  default=1000, help='Number of epochs to train.')
parser.add_argument('--batchsize', type=int, default=4548, help='batchsize')
parser.add_argument('--numneighbors', type=int, default=-1, help='numneighbors')
parser.add_argument('--hidlayers', type=int, default=1, help='hidlayers')
parser.add_argument('--num_runs', type=int, default=20, help='num_runs')
parser.add_argument('--a', type=float, default=0.6, help='weight of label similarity')
parser.add_argument('--b', type=float, default=0.3, help='weight of feature similarity')
parser.add_argument('--c', type=float, default=0.1, help='weight of scale-free')
parser.add_argument('--p', type=float, default=0.5, help='parameter p')
parser.add_argument('--alpha', type=float, default=0.7, help='weight of loss')
parser.add_argument('--beta', type=float, default=0.2, help='weight of label similarity')
parser.add_argument('--gamma', type=float, default=0.1, help='weight of feature similarity')
parser.add_argument('--use_class_weight', action='store_true', help='use balanced class weight in loss for minority classes')
args = parser.parse_args()
numneighbors=args.numneighbors
batchsize=args.batchsize
attack_rate=args.attack_rate
epochs=args.epochs
num_runs=args.num_runs
p=args.p

label_to_index,labels,features,edge_index=load_data(args.year,args.Q,args.attack_rate)
train_mask,test_mask=preprocess()

# 标签分布（便于诊断类别不平衡）
labels_np = labels.numpy()
train_labels = labels_np[train_mask.numpy()]
test_labels = labels_np[test_mask.numpy()]
num_classes = len(label_to_index)
train_counts = [int((train_labels == c).sum()) for c in range(num_classes)]
test_counts = [int((test_labels == c).sum()) for c in range(num_classes)]
print("Label distribution: train", dict(zip(range(num_classes), train_counts)), "test", dict(zip(range(num_classes), test_counts)))

# 可选：类别权重（用于损失函数，缓解少数类召回低）
if getattr(args, 'use_class_weight', False):
    cw = compute_class_weight('balanced', classes=np.arange(num_classes), y=train_labels)
    args.class_weight = torch.FloatTensor(cw)
else:
    args.class_weight = None

### Normalize features
scaler = MinMaxScaler()
features = features.numpy()
scaler.fit(features[:int(0.5*features.shape[0])])
features_norm = scaler.transform(features)
features_norm = torch.FloatTensor(features_norm)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
data = Data(x = features_norm, edge_index = edge_index.t().contiguous(), y = labels).to(device)
if args.method == "PSAGNN":
    psagnn = PSAGNNNet(features.shape[1], len(label_to_index), hiddim=args.hiddim, droprate=args.droprate,hidlayers=args.hidlayers).to(device)
    model = Model(psagnn, args, device)
if args.method == "SAGNN":
    sagnn = SAGNNNet(features.shape[1], len(label_to_index), hiddim=args.hiddim, droprate=args.droprate,hidlayers=args.hidlayers, p = args.p).to(device)
    from SAGNN import Model
    model = Model(sagnn, args, device)

# 不用 NeighborLoader，手动构建 train/test 子图 batch（避免 pyg-lib/torch-sparse）
batch = _build_subgraph_batch(data, train_mask, device)
testbatch = _build_subgraph_batch(data, test_mask, device)

x = data.x.unsqueeze(0).expand(1, -1, -1).clone()
drop_all = torch.bernoulli(torch.ones([x.size(0), x.size(1)], device=x.device) * p)


if args.method == "PSAGNN":
    m = 0
    best_acc = 0.0
    best_tru, best_pred = None, None
    edge_drop = []
    edge0, edge1 = 0, 0
    for epoch in tqdm(range(args.epochs)):
        drop_all, m, edge_drop, edge0, edge1 = model.fit(epoch, batch, drop_all, m, edge_drop, edge0, edge1)
        tru, pred = model.test(testbatch, drop_all, x)
        accuracy = accuracy_score(tru, pred)
        if accuracy > best_acc:
            best_acc = accuracy
            best_tru, best_pred = tru, pred
            print("epoch {}".format(epoch))
            print(accuracy)

    # 输出格式与模块四一致
    report = classification_report(best_tru, best_pred, digits=4) if best_tru is not None else ""
    print("\n==== 测试集评估结果 ====")
    print("Accuracy: {:.4f}".format(best_acc))
    print("\nClassification report (label 0~3 对应评级 1~4):")
    print(report)

    # 追加写入 results/psagnn_results.csv，便于与模块四对比
    try:
        _root = Path(__file__).resolve().parent.parent.parent.parent
        results_dir = _root / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        csv_path = results_dir / "psagnn_results.csv"
        macro_f1 = float(f1_score(best_tru, best_pred, average="macro")) if best_tru else 0.0
        file_exists = csv_path.exists()
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if not file_exists:
                w.writerow(["year", "quarter", "attack_rate", "model", "accuracy", "macro_f1"])
            w.writerow([args.year, args.Q, args.attack_rate, "PSAGNN", round(best_acc, 6), round(macro_f1, 6)])
    except Exception as e:
        print("[WARN] 写入 psagnn_results.csv 失败: {}".format(e))

if args.method == "SAGNN":
    best_acc = 0.0
    best_tru, best_pred = None, None
    for epoch in tqdm(range(args.epochs)):
        drop_all = model.fit(epoch, batch, drop_all)
        tru, pred = model.test(testbatch, drop_all)
        trub, predb = tru[:batchsize], pred[:batchsize]
        accuracy = accuracy_score(trub, predb)
        if accuracy > best_acc:
            best_acc = accuracy
            best_tru, best_pred = trub, predb
            print("epoch {}".format(epoch))
            print(accuracy)
    report = classification_report(best_tru, best_pred, digits=4) if best_tru is not None else ""
    print("\n==== 测试集评估结果 ====")
    print("Accuracy: {:.4f}".format(best_acc))
    print("\nClassification report (label 0~3 对应评级 1~4):")
    print(report)
    try:
        _root = Path(__file__).resolve().parent.parent.parent.parent
        results_dir = _root / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        csv_path = results_dir / "psagnn_results.csv"
        macro_f1 = float(f1_score(best_tru, best_pred, average="macro")) if best_tru else 0.0
        file_exists = csv_path.exists()
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if not file_exists:
                w.writerow(["year", "quarter", "attack_rate", "model", "accuracy", "macro_f1"])
            w.writerow([args.year, args.Q, args.attack_rate, "SAGNN", round(best_acc, 6), round(macro_f1, 6)])
    except Exception as e:
        print("[WARN] 写入 psagnn_results.csv 失败: {}".format(e))

      
