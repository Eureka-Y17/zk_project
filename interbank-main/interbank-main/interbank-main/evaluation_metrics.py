"""
异常检测评估指标模块
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    precision_recall_curve, roc_curve
)
from typing import Dict, Optional, List, Tuple


def evaluate_anomaly_detection(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray] = None
) -> Dict:
    """
    评估异常检测结果
    
    参数:
        y_true: 真实标签（0/1），shape: (n_samples,)
        y_pred: 预测标签（0/1），shape: (n_samples,)
        y_score: 预测分数（可选），shape: (n_samples,)
        
    返回:
        metrics: 评估指标字典
    """
    # 确保是numpy数组
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    # 核心指标
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)
    
    # 混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
    else:
        # 处理只有一类的情况
        if len(np.unique(y_true)) == 1:
            if y_true[0] == 0:
                tn, fp, fn, tp = len(y_true), 0, 0, 0
            else:
                tn, fp, fn, tp = 0, 0, 0, len(y_true)
        else:
            tn, fp, fn, tp = 0, 0, 0, 0
    
    # 计算其他指标
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    
    metrics = {
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'accuracy': float(accuracy),
        'fpr': float(fpr),
        'fnr': float(fnr),
        'tp': int(tp),
        'fp': int(fp),
        'tn': int(tn),
        'fn': int(fn),
        'num_anomalies_detected': int(tp + fp),
        'num_true_anomalies': int(tp + fn),
        'num_normal_detected': int(tn + fp),
        'num_true_normal': int(tn + fn)
    }
    
    # AUC指标（如果有预测分数）
    if y_score is not None:
        y_score = np.array(y_score).flatten()
        try:
            # 确保y_score长度与y_true相同
            if len(y_score) != len(y_true):
                print(f"⚠️ 警告: y_score长度({len(y_score)})与y_true长度({len(y_true)})不匹配")
                metrics['auc_roc'] = None
                metrics['auc_pr'] = None
            else:
                # 检查是否有足够的正负样本
                if len(np.unique(y_true)) < 2:
                    metrics['auc_roc'] = None
                    metrics['auc_pr'] = None
                else:
                    auc_roc = roc_auc_score(y_true, y_score)
                    auc_pr = average_precision_score(y_true, y_score)
                    
                    metrics['auc_roc'] = float(auc_roc)
                    metrics['auc_pr'] = float(auc_pr)
        except Exception as e:
            print(f"⚠️ 计算AUC时出错: {str(e)}")
            metrics['auc_roc'] = None
            metrics['auc_pr'] = None
    
    return metrics


def compare_models(results: Dict[str, Dict]) -> pd.DataFrame:
    """
    对比多个模型的结果
    
    参数:
        results: 模型结果字典，格式：{model_name: metrics_dict}
        
    返回:
        comparison_df: 对比表格（DataFrame）
    """
    comparison_data = []
    for model_name, metrics in results.items():
        if metrics:
            comparison_data.append({
                'Model': model_name,
                'Precision': metrics.get('precision', 0),
                'Recall': metrics.get('recall', 0),
                'F1-Score': metrics.get('f1_score', 0),
                'Accuracy': metrics.get('accuracy', 0),
                'AUC-PR': metrics.get('auc_pr', 0) if metrics.get('auc_pr') is not None else 'N/A',
                'AUC-ROC': metrics.get('auc_roc', 0) if metrics.get('auc_roc') is not None else 'N/A',
                'TP': metrics.get('tp', 0),
                'FP': metrics.get('fp', 0),
                'FN': metrics.get('fn', 0),
                'TN': metrics.get('tn', 0)
            })
    
    df = pd.DataFrame(comparison_data)
    return df


def print_metrics(metrics: Dict, model_name: str = "Model"):
    """
    打印评估指标
    
    参数:
        metrics: 评估指标字典
        model_name: 模型名称
    """
    print(f"\n{'='*60}")
    print(f"{model_name} 评估结果")
    print(f"{'='*60}")
    print(f"精确率 (Precision): {metrics.get('precision', 0):.4f}")
    print(f"召回率 (Recall): {metrics.get('recall', 0):.4f}")
    print(f"F1-Score: {metrics.get('f1_score', 0):.4f}")
    print(f"准确率 (Accuracy): {metrics.get('accuracy', 0):.4f}")
    if metrics.get('auc_pr') is not None:
        print(f"AUC-PR: {metrics.get('auc_pr', 0):.4f}")
    if metrics.get('auc_roc') is not None:
        print(f"AUC-ROC: {metrics.get('auc_roc', 0):.4f}")
    print(f"\n混淆矩阵:")
    print(f"  TP (真正例): {metrics.get('tp', 0)}")
    print(f"  FP (假正例): {metrics.get('fp', 0)}")
    print(f"  TN (真负例): {metrics.get('tn', 0)}")
    print(f"  FN (假负例): {metrics.get('fn', 0)}")
    print(f"\n检测统计:")
    print(f"  检测到的异常数: {metrics.get('num_anomalies_detected', 0)}")
    print(f"  真实异常数: {metrics.get('num_true_anomalies', 0)}")
    print(f"  误报率 (FPR): {metrics.get('fpr', 0):.4f}")
    print(f"  漏报率 (FNR): {metrics.get('fnr', 0):.4f}")


def convert_anomaly_nodes_to_binary(anomaly_nodes: List[int], num_nodes: int) -> np.ndarray:
    """
    将异常节点列表转换为二进制标签数组
    
    参数:
        anomaly_nodes: 异常节点索引列表
        num_nodes: 总节点数
        
    返回:
        binary_labels: 二进制标签数组（0/1）
    """
    binary_labels = np.zeros(num_nodes, dtype=int)
    if anomaly_nodes:
        binary_labels[anomaly_nodes] = 1
    return binary_labels


def convert_rating_predictions_to_anomaly(predictions: np.ndarray, anomaly_rating: int = 4) -> np.ndarray:
    """
    将评级预测结果转换为异常检测结果
    
    参数:
        predictions: 评级预测结果（1-4）
        anomaly_rating: 视为异常的评级值（默认4=D级）
        
    返回:
        anomaly_binary: 异常检测二进制标签（0/1）
    """
    anomaly_binary = (predictions == anomaly_rating).astype(int)
    return anomaly_binary
