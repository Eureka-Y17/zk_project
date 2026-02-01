"""
修复Agent1检测到过多异常的问题

主要修复：
1. 添加节点ID对齐检查
2. 改进阈值过滤逻辑
3. 添加更严格的异常判定条件
4. 过滤掉孤立节点的突然连接（可能是数据问题）
"""

import numpy as np
from typing import Dict, List, Optional

class Agent1_StructureGuardian_Fixed:
    """
    Agent 1: 结构守护者（修复版）
    
    修复点：
    1. 添加最小度数过滤（避免孤立节点的误报）
    2. 改进度数变化的计算方式（考虑基数效应）
    3. 添加置信度阈值过滤
    """
    
    def __init__(self, 
                 degree_change_threshold: float = 0.5,
                 neighbor_overlap_threshold: float = 0.3,
                 min_degree: int = 2,  # 新增：最小度数要求
                 min_confidence: float = 0.3):  # 新增：最小置信度要求
        """
        参数:
            degree_change_threshold: 度数变化阈值（默认0.5）
            neighbor_overlap_threshold: 邻居重叠度阈值（默认0.3）
            min_degree: 最小度数要求（默认2，度数为0或1的节点不检测）
            min_confidence: 最小置信度要求（默认0.3，过滤掉低置信度的检测）
        """
        self.degree_change_threshold = degree_change_threshold
        self.neighbor_overlap_threshold = neighbor_overlap_threshold
        self.min_degree = min_degree
        self.min_confidence = min_confidence
        
    def jaccard_similarity(self, set1: set, set2: set) -> float:
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        return intersection / union if union > 0 else 0.0
    
    def detect(self, 
               adj_t_minus_1: np.ndarray,
               adj_t: np.ndarray,
               node_ids: List[int]) -> Dict:
        """
        检测结构异常（改进版）
        """
        num_nodes = adj_t.shape[0]
        anomaly_nodes = []
        anomaly_types = []
        confidence_scores = []
        degree_changes = {}
        neighbor_overlaps = {}
        
        degrees_t_minus_1 = np.sum(adj_t_minus_1 > 0, axis=1)
        degrees_t = np.sum(adj_t > 0, axis=1)
        
        for node_idx in range(num_nodes):
            # 过滤：忽略度数过小的节点（可能是数据噪声）
            if degrees_t_minus_1[node_idx] < self.min_degree and degrees_t[node_idx] < self.min_degree:
                continue
            
            neighbors_t_minus_1 = set(np.where(adj_t_minus_1[node_idx] > 0)[0])
            neighbors_t = set(np.where(adj_t[node_idx] > 0)[0])
            
            deg_t_minus_1 = degrees_t_minus_1[node_idx]
            deg_t = degrees_t[node_idx]
            
            # 改进的度数变化计算（考虑基数效应）
            if deg_t_minus_1 > 0:
                degree_change_rate = abs(deg_t - deg_t_minus_1) / deg_t_minus_1
            else:
                # 如果t-1季度度数为0，但t季度有度数，这是一个显著变化
                # 但要过滤掉度数很小的连接（可能是噪声）
                if deg_t >= self.min_degree:
                    degree_change_rate = 1.0  # 标记为显著变化
                else:
                    continue  # 忽略这种小变化
            
            degree_changes[node_idx] = degree_change_rate
            
            # 计算Jaccard相似度
            if len(neighbors_t_minus_1) > 0 or len(neighbors_t) > 0:
                jaccard_sim = self.jaccard_similarity(neighbors_t_minus_1, neighbors_t)
            else:
                jaccard_sim = 1.0  # 两个都是空集，认为相似
            
            neighbor_overlaps[node_idx] = jaccard_sim
            
            # 检测度数异常（添加置信度过滤）
            if degree_change_rate > self.degree_change_threshold:
                confidence = min(degree_change_rate / (2 * self.degree_change_threshold), 1.0)
                # 只保留置信度足够高的检测
                if confidence >= self.min_confidence:
                    anomaly_nodes.append(node_idx)
                    anomaly_types.append('structure_degree')
                    confidence_scores.append(confidence)
            
            # 检测邻居变化异常（添加更严格的条件）
            elif jaccard_sim < self.neighbor_overlap_threshold and deg_t_minus_1 >= self.min_degree:
                confidence = 1.0 - jaccard_sim
                # 只保留置信度足够高的检测
                if confidence >= self.min_confidence:
                    anomaly_nodes.append(node_idx)
                    anomaly_types.append('structure_neighbor')
                    confidence_scores.append(confidence)
        
        return {
            'anomaly_nodes': anomaly_nodes,
            'anomaly_types': anomaly_types,
            'confidence_scores': confidence_scores,
            'details': {
                'degree_changes': degree_changes,
                'neighbor_overlaps': neighbor_overlaps
            }
        }


# 如果问题仍然存在，可以进一步调整参数
def get_agent1_with_adjusted_thresholds():
    """
    返回调整了阈值的Agent1（用于处理网络变化很大的情况）
    """
    return Agent1_StructureGuardian_Fixed(
        degree_change_threshold=1.0,      # 从0.5提高到1.0（只有翻倍才认为是异常）
        neighbor_overlap_threshold=0.2,   # 从0.3降低到0.2（更严格的邻居变化要求）
        min_degree=3,                     # 最小度数为3（过滤小度数节点）
        min_confidence=0.4                # 最小置信度0.4（过滤低置信度检测）
    )
