"""
模块一：多智能体驱动的结构-特征联合异常检测

说明：
- 本文件已恢复为原始逻辑（论文/项目作者版本），不再对各 Agent 的内部检测公式做复杂改动。
- 仅在 Agent4（协调者）的融合阶段增加了一个稳定的“Top-K/Top-百分比”后处理逻辑，
  避免出现“要么 0 个异常，要么 2000 多个异常”的极端情况。
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import warnings
import pickle
import os

warnings.filterwarnings('ignore')

# 导入数据预处理模块
from data_preprocessing import DataPreprocessor

# 导入奖励函数和危机标签模块
# 注意：已移除真实标签相关导入，改为无监督评估
# from reward_functions import RewardFunctionCalculator  # 已删除
# from crisis_labels import CrisisLabelLoader  # 已删除


class Agent1_StructureGuardian:
    """
    Agent 1: 结构守护者
    
    功能：监测网络拓扑结构异常
    检测内容：
    1. 节点度数变化：监测当前季度与上季度相比，节点度数的变化
    2. 邻居Jaccard相似度：监测节点邻居的重叠程度
    
    触发条件：
    - 度数变化 > 50%（可配置）
    - 邻居重叠度 < 0.3（可配置）
    
    输出：
    - 异常节点列表
    - 异常类型：'structure_degree' 或 'structure_neighbor'
    - 置信度分数（基于变化幅度）
    """
    
    def __init__(self, 
                 degree_change_threshold: float = 1.0,   # 度数变化阈值，从0.5提高到1.0（翻倍才认为是异常，更严格）
                 neighbor_overlap_threshold: float = 0.25,  # 邻居重叠度阈值，从0.3降低到0.25（更严格的邻居变化要求）
                 min_degree: int = 3,                    # 最小度数要求，从2提高到3（过滤更多小度数节点，减少噪声）
                 min_confidence: float = 0.6):           # 最小置信度要求，从0.3提高到0.6（更高置信度要求，减少误报）
        """
        初始化结构守护者
        
        参数:
            degree_change_threshold: 度数变化阈值，默认0.5（即50%）
            neighbor_overlap_threshold: 邻居重叠度阈值，默认0.3
            min_degree: 最小度数要求，默认2（度数为0或1的节点不检测，避免孤立节点误报）
            min_confidence: 最小置信度要求，默认0.3（过滤低置信度检测）
        """
        self.degree_change_threshold = degree_change_threshold
        self.neighbor_overlap_threshold = neighbor_overlap_threshold
        self.min_degree = min_degree
        self.min_confidence = min_confidence
        
    def jaccard_similarity(self, set1: set, set2: set) -> float:
        """
        计算两个集合的Jaccard相似度
        """
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        return intersection / union if union > 0 else 0.0
    
    def detect(self, 
               adj_t_minus_1: np.ndarray,
               adj_t: np.ndarray,
               node_ids: List[int]) -> Dict:
        """
        检测结构异常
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
            # 过滤：忽略度数过小的节点（可能是数据噪声或孤立节点）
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
            
            # 检测邻居变化异常（添加更严格的条件和置信度过滤）
            elif jaccard_sim < self.neighbor_overlap_threshold and deg_t_minus_1 >= self.min_degree:
                confidence = 1.0 - jaccard_sim
                # 只保留置信度足够高的检测
                if confidence >= self.min_confidence:
                    anomaly_nodes.append(node_idx)
                    anomaly_types.append('structure_neighbor')
                    confidence_scores.append(confidence)
        
        # 统计诊断信息（方便分析Agent1为什么报这么多/这么少）
        if degree_changes:
            degree_vals = np.array(list(degree_changes.values()))
        else:
            degree_vals = np.array([0.0])
        if neighbor_overlaps:
            jaccard_vals = np.array(list(neighbor_overlaps.values()))
        else:
            jaccard_vals = np.array([1.0])

        stats = {
            'degree_change': {
                'min': float(np.min(degree_vals)),
                'max': float(np.max(degree_vals)),
                'mean': float(np.mean(degree_vals)),
                'median': float(np.median(degree_vals)),
                'threshold': float(self.degree_change_threshold),
            },
            'neighbor_jaccard': {
                'min': float(np.min(jaccard_vals)),
                'max': float(np.max(jaccard_vals)),
                'mean': float(np.mean(jaccard_vals)),
                'median': float(np.median(jaccard_vals)),
                'threshold': float(self.neighbor_overlap_threshold),
            },
            'anomaly_counts': {
                'structure_degree': int(sum(1 for t in anomaly_types if t == 'structure_degree')),
                'structure_neighbor': int(sum(1 for t in anomaly_types if t == 'structure_neighbor')),
            }
        }
        
        return {
            'anomaly_nodes': anomaly_nodes,
            'anomaly_types': anomaly_types,
            'confidence_scores': confidence_scores,
            'details': {
                'degree_changes': degree_changes,
                'neighbor_overlaps': neighbor_overlaps,
                'stats': stats
            }
        }


class Agent2_FeatureSentinel:
    """
    Agent 2: 特征哨兵（优化版）
    
    功能：监测财务特征关联约束下的协同操控
    
    优化点：
    1. 支持保存和加载历史数据（跨运行保持）
    2. 降低初始工作门槛（从3个历史值降到2个）
    3. 添加更详细的诊断信息
    """
    
    def __init__(self,
                 correlation_deviation_sigma: float = 2.0,
                 min_group_size: int = 2,
                 min_historical_samples: int = 2,  # 优化：从3降到2
                 history_file: Optional[str] = None):  # 新增：历史数据文件路径
        self.correlation_deviation_sigma = correlation_deviation_sigma
        self.min_group_size = min_group_size
        self.min_historical_samples = min_historical_samples
        self.history_file = history_file
        
        # 尝试加载历史数据
        self.historical_correlations = defaultdict(list)
        if history_file and os.path.exists(history_file):
            try:
                with open(history_file, 'rb') as f:
                    self.historical_correlations = pickle.load(f)
            except Exception as e:
                print(f"   Agent2: 加载历史数据失败: {e}")
    
    def save_history(self):
        """保存历史数据到文件"""
        if self.history_file:
            try:
                os.makedirs(os.path.dirname(self.history_file) if os.path.dirname(self.history_file) else '.', exist_ok=True)
                with open(self.history_file, 'wb') as f:
                    pickle.dump(self.historical_correlations, f)
            except Exception as e:
                print(f"   Agent2: 保存历史数据失败: {e}")
    
    def compute_group_correlation(self, 
                                  feature_matrix: np.ndarray,
                                  feature_indices: List[int]) -> Optional[float]:
        if len(feature_indices) < self.min_group_size:
            return None
        group_features = feature_matrix[:, feature_indices]
        correlation_matrix = np.corrcoef(group_features.T)
        upper_tri = np.triu(correlation_matrix, k=1)
        non_zero_elements = upper_tri[upper_tri != 0]
        if len(non_zero_elements) == 0:
            return None
        return np.abs(non_zero_elements).mean()
    
    def update_historical_stats(self, group_name: str, correlation_value: float):
        self.historical_correlations[group_name].append(correlation_value)
        if len(self.historical_correlations[group_name]) > 100:
            self.historical_correlations[group_name].pop(0)
    
    def detect(self,
               feature_matrix_t: np.ndarray,
               feature_group_indices: Dict[str, List[int]],
               node_ids: List[int]) -> Dict:
        num_nodes = feature_matrix_t.shape[0]
        anomaly_nodes = []
        anomaly_types = []
        confidence_scores = []
        anomaly_groups = []
        group_correlations = {}
        deviations = {}
        
        stats_info = {
            'groups_with_insufficient_history': [],
            'groups_with_zero_deviation': [],
            'groups_tested': []
        }
        
        for group_name, feature_indices in feature_group_indices.items():
            if len(feature_indices) < self.min_group_size:
                continue
            
            correlation_value = self.compute_group_correlation(feature_matrix_t, feature_indices)
            if correlation_value is None:
                continue
            
            group_correlations[group_name] = correlation_value
            historical_values = self.historical_correlations.get(group_name, [])
            stats_info['groups_tested'].append(group_name)
            
            if len(historical_values) < self.min_historical_samples:
                stats_info['groups_with_insufficient_history'].append({
                    'group': group_name,
                    'history_count': len(historical_values),
                    'required': self.min_historical_samples
                })
                self.update_historical_stats(group_name, correlation_value)
                continue
            
            historical_mean = np.mean(historical_values)
            historical_std = np.std(historical_values)
            if historical_std == 0:
                historical_std = 1e-8
                stats_info['groups_with_zero_deviation'].append(group_name)
            
            deviation = abs(correlation_value - historical_mean) / historical_std
            deviations[group_name] = deviation
            
            if deviation > self.correlation_deviation_sigma:
                group_features = feature_matrix_t[:, feature_indices]
                
                # 修复：先计算所有节点的平均距离，然后使用全局阈值
                # 而不是对每个节点单独计算阈值（这样会导致阈值过于严格）
                all_avg_distances = []
                for node_idx in range(num_nodes):
                    node_features = group_features[node_idx]
                    other_nodes_features = np.delete(group_features, node_idx, axis=0)
                    distances = np.sqrt(np.sum((node_features - other_nodes_features) ** 2, axis=1))
                    avg_distance = np.mean(distances)
                    all_avg_distances.append(avg_distance)
                
                # 使用全局阈值（所有节点平均距离的85%分位数，进一步放宽）
                # 修复：从90%降低到85%，使检测更敏感
                if len(all_avg_distances) > 0:
                    global_distance_threshold = np.percentile(all_avg_distances, 85)  # 从90%降低到85%
                    
                    # 备用方法：如果85%阈值仍然检测不到节点，使用Z-score方法
                    # 计算所有平均距离的均值和标准差
                    mean_dist = np.mean(all_avg_distances)
                    std_dist = np.std(all_avg_distances) + 1e-8
                    
                    # 现在检查哪些节点的平均距离超过全局阈值，或Z-score > 1.5
                    for node_idx in range(num_nodes):
                        avg_dist = all_avg_distances[node_idx]
                        z_score = (avg_dist - mean_dist) / std_dist
                        
                        # 双重条件：距离阈值 OR Z-score异常
                        if avg_dist > global_distance_threshold or z_score > 1.5:
                            if node_idx not in anomaly_nodes:
                                anomaly_nodes.append(node_idx)
                                anomaly_types.append('feature_correlation')
                                anomaly_groups.append(group_name)
                                confidence = min(deviation / (2 * self.correlation_deviation_sigma), 1.0)
                                confidence_scores.append(confidence)
            
            self.update_historical_stats(group_name, correlation_value)
        
        # 保存历史数据
        self.save_history()
        
        return {
            'anomaly_nodes': anomaly_nodes,
            'anomaly_types': anomaly_types,
            'confidence_scores': confidence_scores,
            'anomaly_groups': anomaly_groups,
            'details': {
                'group_correlations': group_correlations,
                'deviations': deviations,
                'stats_info': stats_info
            }
        }


class Agent3_TemporalDetective:
    """
    Agent 3: 时序侦探（优化版）
    
    功能：监测连续3个季度的节点轨迹，检测评级跳跃但财务指标未改善的情况
    
    优化点：
    1. 支持部分评级数据缺失的情况
    2. 使用相邻季度的数据推算缺失的评级
    3. 插值处理NaN值
    """
    
    def __init__(self,
                 rating_jump_threshold: int = 2,  # 恢复为2：更关注“跨两个等级以上”的大跳
                 financial_improvement_threshold: float = 0.10):  # 保持0.10：财务改善要求适中
        self.rating_jump_threshold = rating_jump_threshold
        self.financial_improvement_threshold = financial_improvement_threshold
        self.key_financial_indices = [0, 1, 2, 9, 36, 51]
    
    def _interpolate_ratings(self, ratings: np.ndarray) -> np.ndarray:
        """插值缺失的评级数据"""
        if ratings is None:
            return None
        
        ratings_filled = ratings.copy()
        nan_mask = np.isnan(ratings_filled)
        
        if np.sum(nan_mask) > 0:
            # 使用前向填充和后向填充
            valid_indices = np.where(~nan_mask)[0]
            if len(valid_indices) > 0:
                for i in range(len(ratings_filled)):
                    if nan_mask[i]:
                        # 找最近的有效值
                        if i > 0 and not nan_mask[i-1]:
                            ratings_filled[i] = ratings_filled[i-1]
                        elif i < len(ratings_filled) - 1 and not nan_mask[i+1]:
                            ratings_filled[i] = ratings_filled[i+1]
        
        return ratings_filled
    
    def detect(self,
               feature_matrix_t_minus_2: np.ndarray,
               feature_matrix_t_minus_1: np.ndarray,
               feature_matrix_t: np.ndarray,
               ratings_t_minus_2: Optional[np.ndarray],
               ratings_t_minus_1: Optional[np.ndarray],
               ratings_t: Optional[np.ndarray],
               node_ids: List[int]) -> Dict:
        # #region agent log
        import json
        try:
            with open(r'c:\Users\33193\Desktop\卷p\项目\.cursor\debug.log', 'a', encoding='utf-8') as f:
                f.write(json.dumps({
                    'sessionId': 'debug-session',
                    'runId': 'run1',
                    'hypothesisId': 'A',
                    'location': 'module1_agent_detection_new.py:370',
                    'message': 'Agent3.detect entry',
                    'data': {
                        'num_nodes': int(feature_matrix_t.shape[0]),
                        'ratings_t_minus_2_type': type(ratings_t_minus_2).__name__,
                        'ratings_t_minus_2_len': len(ratings_t_minus_2) if ratings_t_minus_2 is not None else None,
                        'ratings_t_minus_1_type': type(ratings_t_minus_1).__name__,
                        'ratings_t_minus_1_len': len(ratings_t_minus_1) if ratings_t_minus_1 is not None else None,
                        'ratings_t_type': type(ratings_t).__name__,
                        'ratings_t_len': len(ratings_t) if ratings_t is not None else None
                    },
                    'timestamp': int(__import__('time').time() * 1000)
                }) + '\n')
        except: pass
        # #endregion
        
        num_nodes = feature_matrix_t.shape[0]
        anomaly_nodes = []
        anomaly_types = []
        confidence_scores = []
        
        # 优化：处理部分缺失的评级数据
        has_any_ratings = any(r is not None for r in [ratings_t_minus_2, ratings_t_minus_1, ratings_t])
        
        if not has_any_ratings:
            return {
                'anomaly_nodes': [],
                'anomaly_types': [],
                'confidence_scores': [],
                'details': {'note': '所有评级数据缺失'}
            }
        
        # 使用当前评级数据填充缺失的季度（简化处理）
        if ratings_t_minus_2 is None:
            ratings_t_minus_2 = ratings_t if ratings_t is not None else ratings_t_minus_1
        if ratings_t_minus_1 is None:
            ratings_t_minus_1 = ratings_t if ratings_t is not None else ratings_t_minus_2
        if ratings_t is None:
            ratings_t = ratings_t_minus_1 if ratings_t_minus_1 is not None else ratings_t_minus_2
        
        # 插值处理NaN值
        if ratings_t_minus_2 is not None:
            ratings_t_minus_2 = self._interpolate_ratings(ratings_t_minus_2)
        if ratings_t_minus_1 is not None:
            ratings_t_minus_1 = self._interpolate_ratings(ratings_t_minus_1)
        if ratings_t is not None:
            ratings_t = self._interpolate_ratings(ratings_t)
        
        if ratings_t_minus_2 is None or ratings_t_minus_1 is None or ratings_t is None:
            return {
                'anomaly_nodes': [],
                'anomaly_types': [],
                'confidence_scores': [],
                'details': {'note': '评级数据插值后仍缺失'}
            }
        
        # #region agent log
        try:
            with open(r'c:\Users\33193\Desktop\卷p\项目\.cursor\debug.log', 'a', encoding='utf-8') as f:
                f.write(json.dumps({
                    'sessionId': 'debug-session',
                    'runId': 'run1',
                    'hypothesisId': 'B',
                    'location': 'module1_agent_detection_new.py:410',
                    'message': 'Before loop: ratings lengths',
                    'data': {
                        'num_nodes': num_nodes,
                        'ratings_t_minus_2_len': len(ratings_t_minus_2) if ratings_t_minus_2 is not None else None,
                        'ratings_t_minus_1_len': len(ratings_t_minus_1) if ratings_t_minus_1 is not None else None,
                        'ratings_t_len': len(ratings_t) if ratings_t is not None else None,
                        'ratings_t_minus_2_shape': str(ratings_t_minus_2.shape) if hasattr(ratings_t_minus_2, 'shape') else 'no shape',
                        'ratings_t_minus_1_shape': str(ratings_t_minus_1.shape) if hasattr(ratings_t_minus_1, 'shape') else 'no shape',
                        'ratings_t_shape': str(ratings_t.shape) if hasattr(ratings_t, 'shape') else 'no shape'
                    },
                    'timestamp': int(__import__('time').time() * 1000)
                }) + '\n')
        except: pass
        # #endregion
        
        # 诊断信息：统计评级变化分布
        total_rating_changes = []
        rating_jumps_detected = 0
        financial_check_passed = 0
        financial_check_failed = 0
        
        for node_idx in range(num_nodes):
            # #region agent log
            if node_idx < 5 or node_idx >= num_nodes - 5:  # 只记录前5个和后5个节点
                try:
                    with open(r'c:\Users\33193\Desktop\卷p\项目\.cursor\debug.log', 'a', encoding='utf-8') as f:
                        f.write(json.dumps({
                            'sessionId': 'debug-session',
                            'runId': 'run1',
                            'hypothesisId': 'C',
                            'location': 'module1_agent_detection_new.py:419',
                            'message': f'Loop iteration node_idx={node_idx}',
                            'data': {
                                'node_idx': node_idx,
                                'num_nodes': num_nodes,
                                'ratings_t_minus_2_len': len(ratings_t_minus_2) if ratings_t_minus_2 is not None else None,
                                'ratings_t_minus_1_len': len(ratings_t_minus_1) if ratings_t_minus_1 is not None else None,
                                'ratings_t_len': len(ratings_t) if ratings_t is not None else None
                            },
                            'timestamp': int(__import__('time').time() * 1000)
                        }) + '\n')
                except: pass
            # #endregion
            
            # 确保评级值是标量（处理可能的数组和NaN情况）
            # 先检查数组长度，再提取值
            # 如果评级数组长度小于节点数，跳过该节点
            if (ratings_t_minus_2 is not None and node_idx >= len(ratings_t_minus_2)) or \
               (ratings_t_minus_1 is not None and node_idx >= len(ratings_t_minus_1)) or \
               (ratings_t is not None and node_idx >= len(ratings_t)):
                continue  # 跳过索引越界的节点
            
            # 提取评级值
            try:
                rating_t_minus_2_raw = ratings_t_minus_2[node_idx] if ratings_t_minus_2 is not None else None
                rating_t_minus_1_raw = ratings_t_minus_1[node_idx] if ratings_t_minus_1 is not None else None
                rating_t_raw = ratings_t[node_idx] if ratings_t is not None else None
            except (IndexError, TypeError) as e:
                # #region agent log
                try:
                    with open(r'c:\Users\33193\Desktop\卷p\项目\.cursor\debug.log', 'a', encoding='utf-8') as f:
                        f.write(json.dumps({
                            'sessionId': 'debug-session',
                            'runId': 'run1',
                            'hypothesisId': 'D',
                            'location': 'module1_agent_detection_new.py:489',
                            'message': f'Error accessing ratings[{node_idx}]',
                            'data': {
                                'node_idx': node_idx,
                                'error_type': type(e).__name__,
                                'error_msg': str(e),
                                'ratings_t_minus_2_len': len(ratings_t_minus_2) if ratings_t_minus_2 is not None else None,
                                'ratings_t_minus_1_len': len(ratings_t_minus_1) if ratings_t_minus_1 is not None else None,
                                'ratings_t_len': len(ratings_t) if ratings_t is not None else None
                            },
                            'timestamp': int(__import__('time').time() * 1000)
                        }) + '\n')
                except: pass
                # #endregion
                continue  # 跳过这个节点
            
            # 转换为标量并处理NaN
            try:
                rating_t_minus_2_val = float(rating_t_minus_2_raw)
                if np.isnan(rating_t_minus_2_val):
                    rating_t_minus_2_val = 0.0
            except (TypeError, ValueError):
                rating_t_minus_2_val = 0.0
            
            try:
                rating_t_minus_1_val = float(rating_t_minus_1_raw)
                if np.isnan(rating_t_minus_1_val):
                    rating_t_minus_1_val = 0.0
            except (TypeError, ValueError):
                rating_t_minus_1_val = 0.0
            
            try:
                rating_t_val = float(rating_t_raw)
                if np.isnan(rating_t_val):
                    rating_t_val = 0.0
            except (TypeError, ValueError):
                rating_t_val = 0.0
            
            rating_change_1 = abs(rating_t_minus_1_val - rating_t_minus_2_val)
            rating_change_2 = abs(rating_t_val - rating_t_minus_1_val)
            total_rating_change = abs(rating_t_val - rating_t_minus_2_val)
            total_rating_changes.append(total_rating_change)
            
            # 检测评级跳跃（降低阈值：>=1 即可）
            if total_rating_change >= self.rating_jump_threshold:
                rating_jumps_detected += 1
                
                # 检查财务指标是否改善
                key_features_t_minus_2 = feature_matrix_t_minus_2[node_idx, self.key_financial_indices]
                key_features_t = feature_matrix_t[node_idx, self.key_financial_indices]
                
                # 改进：使用更稳健的财务改善计算（考虑正负值）
                feature_diffs = key_features_t - key_features_t_minus_2
                feature_bases = np.abs(key_features_t_minus_2) + 1e-8
                improvement_ratios = feature_diffs / feature_bases
                # 只考虑正向改善（财务指标提升）
                positive_improvements = improvement_ratios[improvement_ratios > 0]
                if len(positive_improvements) > 0:
                    avg_improvement = np.mean(positive_improvements)
                else:
                    avg_improvement = np.mean(improvement_ratios)  # 如果没有正向改善，使用平均值
                
                # 如果财务改善不足，标记为异常
                if avg_improvement < self.financial_improvement_threshold:
                    financial_check_failed += 1
                    anomaly_nodes.append(node_idx)
                    anomaly_types.append('temporal_rating_jump')
                    # 置信度：基于评级变化幅度和财务改善程度
                    rating_confidence = min(total_rating_change / 3.0, 1.0)
                    financial_penalty = max(0, 1.0 - avg_improvement / self.financial_improvement_threshold)
                    confidence = (rating_confidence + financial_penalty) / 2.0
                    confidence_scores.append(confidence)
                else:
                    financial_check_passed += 1
        
        # 诊断信息汇总
        details = {
            'rating_stats': {
                'min_change': float(np.min(total_rating_changes)) if total_rating_changes else 0,
                'max_change': float(np.max(total_rating_changes)) if total_rating_changes else 0,
                'mean_change': float(np.mean(total_rating_changes)) if total_rating_changes else 0,
                'median_change': float(np.median(total_rating_changes)) if total_rating_changes else 0,
                'nodes_with_jump': rating_jumps_detected,
                'financial_check_passed': financial_check_passed,
                'financial_check_failed': financial_check_failed
            }
        }
        
        return {
            'anomaly_nodes': anomaly_nodes,
            'anomaly_types': anomaly_types,
            'confidence_scores': confidence_scores,
            'details': details
        }


class Agent4_Coordinator:
    """
    Agent 4: 协调者（增强版：支持基于奖励的权重自适应）
    
    功能：汇总前3个智能体的结果，进行加权融合
    
    新增功能：
    - 支持基于奖励函数的权重自适应
    - 支持历史准确率动态更新
    - 支持权重持久化（保存/加载）
    
    修改说明（与原始版本相比）：
    - 原始版本使用固定的 score 阈值（如 0.3）判定异常节点。
    - 为避免"要么 0 个，要么几千个"的极端情况，这里改为：
        1）先计算每个节点的融合得分；
        2）再按得分排序，选取 Top-K 或 Top-百分比 的节点作为最终异常。
    """
    
    def __init__(self,
                 agent_weights: Optional[Dict[str, float]] = None,
                 top_k: Optional[int] = None,
                 top_percent: float = 0.05,
                 enable_rl: bool = True,
                 learning_rate: float = 0.1,
                 weight_history_file: Optional[str] = None):
        """
        初始化协调者
        
        参数:
            agent_weights: 智能体权重字典，默认None（等权重）
            top_k: 最多选取的异常节点数量（绝对数量），None 表示不限制，由 top_percent 控制
            top_percent: 按百分比选取 Top-异常节点，例如 0.05 表示 5%
            enable_rl: 是否启用强化学习（基于奖励的权重自适应）
            learning_rate: 权重更新学习率（默认0.1）
            weight_history_file: 权重历史文件路径（用于持久化），可选
        """
        if agent_weights is None:
            self.agent_weights = {
                'agent1': 1.0 / 3.0,
                'agent2': 1.0 / 3.0,
                'agent3': 1.0 / 3.0
            }
        else:
            self.agent_weights = agent_weights
        
        self.top_k = top_k
        self.top_percent = top_percent
        
        self.historical_accuracy = {
            'agent1': 0.8,
            'agent2': 0.75,
            'agent3': 0.7
        }
        
        # 强化学习相关参数
        self.enable_rl = enable_rl
        self.learning_rate = learning_rate
        self.weight_history_file = weight_history_file
        
        # 加载历史权重（如果存在）
        if weight_history_file and os.path.exists(weight_history_file):
            try:
                with open(weight_history_file, 'rb') as f:
                    saved_data = pickle.load(f)
                    self.agent_weights = saved_data.get('weights', self.agent_weights)
                    self.historical_accuracy = saved_data.get('accuracy', self.historical_accuracy)
                    print(f"[OK] 已加载历史权重和准确率: {weight_history_file}")
            except Exception as e:
                print(f"[WARN] 加载历史权重失败: {e}")
    
    def update_weights_with_reward(self,
                                   rewards_by_agent: Dict[str, float],
                                   normalize: bool = True):
        """
        基于奖励和历史准确率更新权重（修复版）
        
        修复：权重应该与历史准确率正相关，准确率高的Agent权重应该更高
        
        参数:
            rewards_by_agent: 各Agent的奖励分数 {agent_name: reward}
            normalize: 是否归一化权重（确保总和=1）
        """
        if not self.enable_rl:
            return
        
        # 修复：权重应该基于历史准确率，而不是仅仅基于奖励
        # 准确率高的Agent应该获得更高的权重
        
        # 计算每个Agent的综合分数 = 奖励 + 历史准确率权重
        agent_scores = {}
        for agent_name in self.agent_weights:
            reward = rewards_by_agent.get(agent_name, 0.0)
            historical_acc = self.historical_accuracy.get(agent_name, 0.5)
            
            # 综合分数 = 奖励（归一化到0-1） + 历史准确率（已经是0-1）
            # 奖励权重0.3，历史准确率权重0.7（更重视历史表现）
            normalized_reward = reward / 50.0  # 奖励范围0-50，归一化到0-1
            normalized_reward = min(normalized_reward, 1.0)  # 限制在0-1
            
            composite_score = 0.3 * normalized_reward + 0.7 * historical_acc
            agent_scores[agent_name] = composite_score
        
        # 使用softmax将分数转换为权重（确保准确率高的Agent权重更高）
        # 但使用温度参数使分布更平滑
        temperature = 2.0  # 温度参数，越大分布越平滑
        exp_scores = {name: np.exp(score / temperature) for name, score in agent_scores.items()}
        total_exp = sum(exp_scores.values())
        
        if total_exp > 0:
            for agent_name in self.agent_weights:
                # 新权重 = softmax(综合分数)
                new_weight = exp_scores[agent_name] / total_exp
                
                # 软更新：新权重 = 0.3 * 新权重 + 0.7 * 旧权重（平滑过渡）
                old_weight = self.agent_weights[agent_name]
                self.agent_weights[agent_name] = 0.3 * new_weight + 0.7 * old_weight
        
        # 确保权重在合理范围内
        min_weight = 0.1  # 每个Agent至少保留10%的权重
        max_weight = 0.6  # 每个Agent最多60%的权重（防止单一Agent垄断）
        for agent_name in self.agent_weights:
            self.agent_weights[agent_name] = max(min_weight, min(max_weight, self.agent_weights[agent_name]))
        
        # 归一化权重（确保总和=1）
        if normalize:
            total_weight = sum(self.agent_weights.values())
            if total_weight > 0:
                for agent_name in self.agent_weights:
                    self.agent_weights[agent_name] /= total_weight
    
    def update_weights_with_consensus(self,
                                      agent_results: Dict[str, Dict],
                                      normalize: bool = True):
        """
        基于Agent一致性更新权重（无监督方法）
        
        参数:
            agent_results: 各Agent的检测结果 {agent_name: result}
            normalize: 是否归一化权重（确保总和=1）
        """
        if not self.enable_rl:
            return
        
        # 1. 计算每个Agent检测到的节点集合
        agent_nodes_sets = {}
        agent_confidences = {}
        
        for agent_name, result in agent_results.items():
            nodes = set(result.get('anomaly_nodes', []))
            confidences = result.get('confidence_scores', [])
            agent_nodes_sets[agent_name] = nodes
            agent_confidences[agent_name] = np.mean(confidences) if confidences else 0.0
        
        # 2. 计算Agent一致性（与其他Agent的重叠度）
        consensus_scores = {}
        for agent_name in self.agent_weights:
            nodes = agent_nodes_sets.get(agent_name, set())
            if len(nodes) == 0:
                consensus_scores[agent_name] = 0.0
                continue
            
            # 计算与其他Agent的重叠度
            overlaps = []
            for other_name, other_nodes in agent_nodes_sets.items():
                if other_name != agent_name and len(other_nodes) > 0:
                    overlap = len(nodes & other_nodes) / len(nodes) if len(nodes) > 0 else 0.0
                    overlaps.append(overlap)
            
            # 一致性分数 = 平均重叠度 + 置信度分数
            avg_overlap = np.mean(overlaps) if overlaps else 0.0
            confidence_score = agent_confidences.get(agent_name, 0.0)
            
            # 综合分数 = 0.6 * 重叠度 + 0.4 * 置信度
            consensus_scores[agent_name] = 0.6 * avg_overlap + 0.4 * confidence_score
        
        # 3. 计算每个Agent的综合分数
        agent_scores = {}
        for agent_name in self.agent_weights:
            consensus = consensus_scores.get(agent_name, 0.0)
            historical_acc = self.historical_accuracy.get(agent_name, 0.5)
            
            # 综合分数 = 0.4 * 一致性 + 0.6 * 历史准确率
            composite_score = 0.4 * consensus + 0.6 * historical_acc
            agent_scores[agent_name] = composite_score
        
        # 4. 使用softmax将分数转换为权重
        temperature = 2.0
        exp_scores = {name: np.exp(score / temperature) for name, score in agent_scores.items()}
        total_exp = sum(exp_scores.values())
        
        if total_exp > 0:
            for agent_name in self.agent_weights:
                new_weight = exp_scores[agent_name] / total_exp
                old_weight = self.agent_weights[agent_name]
                # 软更新
                self.agent_weights[agent_name] = 0.3 * new_weight + 0.7 * old_weight
        
        # 5. 确保权重在合理范围内
        min_weight = 0.1
        max_weight = 0.6
        for agent_name in self.agent_weights:
            self.agent_weights[agent_name] = max(min_weight, min(max_weight, self.agent_weights[agent_name]))
        
        # 6. 归一化权重
        if normalize:
            total_weight = sum(self.agent_weights.values())
            if total_weight > 0:
                for agent_name in self.agent_weights:
                    self.agent_weights[agent_name] /= total_weight
    
    def update_historical_consensus(self,
                                    agent_results: Dict[str, Dict],
                                    alpha: float = 0.1):
        """
        更新历史一致性（指数移动平均）
        
        参数:
            agent_results: 各Agent的检测结果
            alpha: 平滑系数（默认0.1）
        """
        # 计算当前一致性
        agent_nodes_sets = {}
        for agent_name, result in agent_results.items():
            nodes = set(result.get('anomaly_nodes', []))
            agent_nodes_sets[agent_name] = nodes
        
        current_consensus = {}
        for agent_name in self.historical_accuracy:
            nodes = agent_nodes_sets.get(agent_name, set())
            if len(nodes) == 0:
                current_consensus[agent_name] = 0.0
                continue
            
            overlaps = []
            for other_name, other_nodes in agent_nodes_sets.items():
                if other_name != agent_name and len(other_nodes) > 0:
                    overlap = len(nodes & other_nodes) / len(nodes) if len(nodes) > 0 else 0.0
                    overlaps.append(overlap)
            
            current_consensus[agent_name] = np.mean(overlaps) if overlaps else 0.0
        
        # 更新历史准确率（这里用一致性代替准确率）
        for agent_name in self.historical_accuracy:
            if agent_name in current_consensus:
                current_acc = current_consensus[agent_name]
                old_acc = self.historical_accuracy[agent_name]
                self.historical_accuracy[agent_name] = (1 - alpha) * old_acc + alpha * current_acc
    
    def update_historical_accuracy(self,
                                   accuracy_by_agent: Dict[str, float],
                                   alpha: float = 0.1):
        """
        更新历史准确率（指数移动平均）
        
        参数:
            accuracy_by_agent: 各Agent的当前准确率 {agent_name: accuracy}
            alpha: 平滑系数（默认0.1，即新值占10%权重）
        """
        for agent_name in self.historical_accuracy:
            if agent_name in accuracy_by_agent:
                current_acc = accuracy_by_agent[agent_name]
                old_acc = self.historical_accuracy[agent_name]
                # 指数移动平均
                self.historical_accuracy[agent_name] = (1 - alpha) * old_acc + alpha * current_acc
    
    def save_weights(self):
        """保存权重和准确率到文件"""
        if self.weight_history_file:
            try:
                os.makedirs(os.path.dirname(self.weight_history_file) if os.path.dirname(self.weight_history_file) else '.', exist_ok=True)
                with open(self.weight_history_file, 'wb') as f:
                    pickle.dump({
                        'weights': self.agent_weights,
                        'accuracy': self.historical_accuracy
                    }, f)
            except Exception as e:
                print(f"[WARN] 保存权重失败: {e}")
    
    def weighted_voting(self,
                        results_agent1: Dict,
                        results_agent2: Dict,
                        results_agent3: Dict,
                        num_nodes: int,
                        centrality: Optional[np.ndarray] = None) -> Dict:
        """
        加权投票融合 + Top-K/Top-% 选取异常（增强版：支持中心性加分）
        
        参数:
            results_agent1/2/3: 三个智能体的检测结果
            num_nodes: 节点总数
            centrality: 节点中心性数组（可选，用于给高中心性节点额外加分）
        """
        node_scores = np.zeros(num_nodes)
        node_types = [None] * num_nodes
        
        for agent_name, result, weight in [
            ('agent1', results_agent1, self.agent_weights['agent1']),
            ('agent2', results_agent2, self.agent_weights['agent2']),
            ('agent3', results_agent3, self.agent_weights['agent3'])
        ]:
            anomaly_nodes = result.get('anomaly_nodes', [])
            confidence_scores = result.get('confidence_scores', [])
            anomaly_types = result.get('anomaly_types', [])
            
            # 获取历史准确率（用于调整得分）
            historical_acc = self.historical_accuracy.get(agent_name, 0.5)
            
            for i, node_idx in enumerate(anomaly_nodes):
                # 修复：融合得分应该更重视历史准确率高的Agent
                # 使用历史准确率的1.5次方，使准确率高的Agent影响更大
                acc_weight = historical_acc ** 1.5
                score = confidence_scores[i] * weight * acc_weight
                
                # 新增：对高中心性节点给予额外加分（与严格异常标签定义一致）
                if centrality is not None and node_idx < len(centrality):
                    # 如果节点中心性高于50%分位数，给予20%的额外加分
                    centrality_threshold = np.percentile(centrality, 50.0)
                    if centrality[node_idx] >= centrality_threshold:
                        score *= 1.2  # 20%额外加分
                
                node_scores[node_idx] += score
                
                if node_types[node_idx] is None:
                    node_types[node_idx] = anomaly_types[i]
                elif node_types[node_idx] != anomaly_types[i]:
                    node_types[node_idx] = 'mixed'
        
        # -------- 新的 Top-K / Top-% 后处理逻辑 --------
        # 只考虑得分 > 0 的节点
        non_zero_indices = np.where(node_scores > 0)[0]
        if len(non_zero_indices) == 0:
            return {
                'anomaly_nodes': [],
                'anomaly_types': [],
                'confidence_scores': []
            }
        
        non_zero_scores = node_scores[non_zero_indices]
        
        # 计算应选取的数量：Top-K 与 Top-% 二者取较小者，但至少 1 个
        percent_k = int(len(non_zero_indices) * self.top_percent)
        if percent_k < 1:
            percent_k = 1
        if self.top_k is not None:
            k = min(self.top_k, percent_k, len(non_zero_indices))
        else:
            k = min(percent_k, len(non_zero_indices))
        
        # 选取得分最高的 k 个节点
        top_indices_in_non_zero = np.argsort(non_zero_scores)[-k:][::-1]
        final_anomaly_nodes = non_zero_indices[top_indices_in_non_zero].tolist()
        final_confidence_scores = node_scores[final_anomaly_nodes].tolist()
        final_anomaly_types = [
            node_types[idx] if node_types[idx] is not None else 'unknown'
            for idx in final_anomaly_nodes
        ]
        
        return {
            'anomaly_nodes': final_anomaly_nodes,
            'anomaly_types': final_anomaly_types,
            'confidence_scores': final_confidence_scores
        }


class MultiAgentDetector:
    """
    多智能体异常检测主类
    """
    
    def __init__(self,
                 degree_change_threshold: float = 0.5,
                 neighbor_overlap_threshold: float = 0.3,
                 min_degree: int = 2,
                 min_confidence: float = 0.3,
                 correlation_deviation_sigma: float = 2.0,
        rating_jump_threshold: int = 1,  # 已优化：降低到1，检测评级变化1个等级的情况
        financial_improvement_threshold: float = 0.10,  # 已优化：提高到0.10，更宽松的财务改善要求
                 agent_weights: Optional[Dict[str, float]] = None,
                 top_k: Optional[int] = None,
                 top_percent: float = 0.05,
                 agent2_history_file: Optional[str] = None,  # 新增：Agent2历史数据文件路径
                 verbose: bool = True):  # 新增：是否输出详细信息
        self.verbose = verbose
        
        self.agent1 = Agent1_StructureGuardian(
            degree_change_threshold=degree_change_threshold,
            neighbor_overlap_threshold=neighbor_overlap_threshold,
            min_degree=min_degree,
            min_confidence=min_confidence
        )
        
        self.agent2 = Agent2_FeatureSentinel(
            correlation_deviation_sigma=correlation_deviation_sigma,
            history_file=agent2_history_file,
            min_historical_samples=2  # 优化：降低门槛
        )
        
        self.agent3 = Agent3_TemporalDetective(
            rating_jump_threshold=rating_jump_threshold,
            financial_improvement_threshold=financial_improvement_threshold
        )
        
        self.agent4 = Agent4_Coordinator(
            agent_weights=agent_weights,
            top_k=top_k,
            top_percent=top_percent,
            enable_rl=True,  # 启用强化学习
            learning_rate=0.1,
            weight_history_file="agent4_weights_history.pkl"  # 权重持久化文件
        )
        
        # 注意：已移除真实标签相关代码，改为无监督评估
        # self.reward_calculator = RewardFunctionCalculator()  # 已删除
        # self.crisis_loader = CrisisLabelLoader(data_path=None)  # 已删除
    
    def detect_anomalies(self,
                         node_features_t_minus_2: np.ndarray,
                         node_features_t_minus_1: np.ndarray,
                         node_features_t: np.ndarray,
                         adj_t_minus_2: np.ndarray,
                         adj_t_minus_1: np.ndarray,
                         adj_t: np.ndarray,
                         node_ids: List[int],
                         feature_group_indices: Dict[str, List[int]],
                         ratings_t_minus_2: Optional[np.ndarray] = None,
                         ratings_t_minus_1: Optional[np.ndarray] = None,
                         ratings_t: Optional[np.ndarray] = None,
                         current_year: Optional[int] = None,
                         current_quarter: Optional[int] = None,
                         node_names: Optional[List[str]] = None,
                         compute_rewards: bool = True) -> Dict:
        """
        执行异常检测
        
        参数:
            current_year: 当前年份（用于加载危机标签）
            current_quarter: 当前季度（用于加载危机标签）
            node_names: 节点名称列表（用于关键词匹配）
            compute_rewards: 是否计算奖励函数并更新权重
        """
        if self.verbose:
            print("\n=== 模块一检测开始 ===")
        
        result1 = self.agent1.detect(adj_t_minus_1, adj_t, node_ids)
        if self.verbose:
            print(f"Agent1: 检测到 {len(result1['anomaly_nodes'])} 个异常节点")
            # 输出Agent1的诊断信息：度数变化 & 邻居相似度分布
            stats1 = result1.get('details', {}).get('stats', {})
            if stats1:
                deg_s = stats1.get('degree_change', {})
                jac_s = stats1.get('neighbor_jaccard', {})
                ac_s = stats1.get('anomaly_counts', {})
                print(f"  - 度数变化: 最小={deg_s.get('min', 0):.2f}, 最大={deg_s.get('max', 0):.2f}, "
                      f"平均={deg_s.get('mean', 0):.2f}, 中位数={deg_s.get('median', 0):.2f}, "
                      f"阈值={deg_s.get('threshold', 0):.2f}")
                print(f"  - 邻居Jaccard: 最小={jac_s.get('min', 0):.2f}, 最大={jac_s.get('max', 0):.2f}, "
                      f"平均={jac_s.get('mean', 0):.2f}, 中位数={jac_s.get('median', 0):.2f}, "
                      f"阈值={jac_s.get('threshold', 0):.2f}")
                print(f"  - Agent1内部类型统计: degree={ac_s.get('structure_degree', 0)} 个, "
                      f"neighbor={ac_s.get('structure_neighbor', 0)} 个")
        
        result2 = self.agent2.detect(node_features_t, feature_group_indices, node_ids)
        if self.verbose:
            print(f"Agent2: 检测到 {len(result2['anomaly_nodes'])} 个异常节点")
            stats = result2.get('details', {}).get('stats_info', {})
            details = result2.get('details', {})
            deviations = details.get('deviations', {})
            group_correlations = details.get('group_correlations', {})
            
            if stats.get('groups_with_insufficient_history'):
                print(f"  - {len(stats['groups_with_insufficient_history'])} 个特征组历史数据不足（需要积累）")
            
            # 诊断信息：显示哪些特征组偏离了，但为什么没有检测到节点
            if deviations:
                print(f"  - 特征组偏离统计: {len(deviations)} 个特征组偏离超过阈值")
                for group_name, dev in list(deviations.items())[:3]:  # 只显示前3个
                    corr = group_correlations.get(group_name, 0)
                    print(f"    * {group_name}: 偏离={dev:.2f}σ, 当前相关系数={corr:.4f}")
                if len(deviations) > 3:
                    print(f"    ... 还有 {len(deviations) - 3} 个特征组偏离")
            
            # 如果偏离了但没有检测到节点，说明距离阈值太严格
            if len(deviations) > 0 and len(result2['anomaly_nodes']) == 0:
                print(f"  [WARN] 警告: 有 {len(deviations)} 个特征组偏离，但未检测到异常节点")
                print(f"     可能原因: 距离阈值(95%分位数)太严格，或节点特征分布较均匀")
        
        result3 = self.agent3.detect(
            node_features_t_minus_2,
            node_features_t_minus_1,
            node_features_t,
            ratings_t_minus_2,
            ratings_t_minus_1,
            ratings_t,
            node_ids
        )
        if self.verbose:
            print(f"Agent3: 检测到 {len(result3['anomaly_nodes'])} 个异常节点")
            # 输出Agent3的诊断信息
            rating_stats = result3.get('details', {}).get('rating_stats', {})
            if rating_stats:
                print(f"  - 评级变化统计: 最小={rating_stats.get('min_change', 0):.2f}, "
                      f"最大={rating_stats.get('max_change', 0):.2f}, "
                      f"平均={rating_stats.get('mean_change', 0):.2f}, "
                      f"中位数={rating_stats.get('median_change', 0):.2f}")
                print(f"  - 评级跳跃节点数: {rating_stats.get('nodes_with_jump', 0)} 个 "
                      f"(阈值={self.agent3.rating_jump_threshold})")
                print(f"  - 财务检查: {rating_stats.get('financial_check_passed', 0)} 个通过, "
                      f"{rating_stats.get('financial_check_failed', 0)} 个未通过")
        
        num_nodes = node_features_t.shape[0]
        
        # 计算节点中心性（在融合之前计算，用于中心性加分）
        degrees = np.sum(adj_t > 0, axis=1)
        centrality = degrees / (degrees.max() + 1e-8)  # 归一化
        
        # 融合各Agent的检测结果（传入中心性用于加分）
        final_result = self.agent4.weighted_voting(result1, result2, result3, num_nodes, centrality=centrality)
        
        if self.verbose:
            print(f"\n融合后: {len(final_result['anomaly_nodes'])} 个异常节点")
            type_counts = pd.Series(final_result['anomaly_types']).value_counts()
            for atype, count in type_counts.items():
                print(f"  - {atype}: {count} 个")
        
        # 计算Agent一致性并更新权重（无监督方法）
        consensus_info = {}
        if compute_rewards and self.agent4.enable_rl:
            try:
                # 1. 计算Agent一致性
                agent_results = {
                    'agent1': result1,
                    'agent2': result2,
                    'agent3': result3
                }
                
                agent_nodes_sets = {}
                agent_confidences = {}
                for agent_name, result in agent_results.items():
                    nodes = set(result.get('anomaly_nodes', []))
                    confidences = result.get('confidence_scores', [])
                    agent_nodes_sets[agent_name] = nodes
                    agent_confidences[agent_name] = np.mean(confidences) if confidences else 0.0
                
                # 2. 计算一致性统计
                consensus_stats = {}
                for agent_name in agent_nodes_sets:
                    nodes = agent_nodes_sets[agent_name]
                    overlaps = []
                    for other_name, other_nodes in agent_nodes_sets.items():
                        if other_name != agent_name and len(other_nodes) > 0:
                            overlap = len(nodes & other_nodes) / len(nodes) if len(nodes) > 0 else 0.0
                            overlaps.append(overlap)
                    
                    consensus_stats[agent_name] = {
                        'detected_count': len(nodes),
                        'avg_overlap': np.mean(overlaps) if overlaps else 0.0,
                        'confidence': agent_confidences.get(agent_name, 0.0)
                    }
                
                # 3. 更新权重（基于一致性）
                self.agent4.update_weights_with_consensus(agent_results)
                
                # 4. 更新历史一致性
                self.agent4.update_historical_consensus(agent_results)
                
                # 5. 保存权重
                self.agent4.save_weights()
                
                consensus_info = {
                    'consensus_stats': consensus_stats,
                    'weights': self.agent4.agent_weights.copy(),
                    'historical_accuracy': self.agent4.historical_accuracy.copy()
                }
                
                if self.verbose:
                    print(f"\nAgent一致性统计（无监督评估）:")
                    print(f"  - Agent1: 检测{consensus_stats['agent1']['detected_count']}个, "
                          f"平均重叠度{consensus_stats['agent1']['avg_overlap']:.3f}, "
                          f"置信度{consensus_stats['agent1']['confidence']:.3f}")
                    print(f"  - Agent2: 检测{consensus_stats['agent2']['detected_count']}个, "
                          f"平均重叠度{consensus_stats['agent2']['avg_overlap']:.3f}, "
                          f"置信度{consensus_stats['agent2']['confidence']:.3f}")
                    print(f"  - Agent3: 检测{consensus_stats['agent3']['detected_count']}个, "
                          f"平均重叠度{consensus_stats['agent3']['avg_overlap']:.3f}, "
                          f"置信度{consensus_stats['agent3']['confidence']:.3f}")
                    
                    print(f"\n权重更新（基于一致性）:")
                    print(f"  - Agent1权重: {self.agent4.agent_weights['agent1']:.4f}")
                    print(f"  - Agent2权重: {self.agent4.agent_weights['agent2']:.4f}")
                    print(f"  - Agent3权重: {self.agent4.agent_weights['agent3']:.4f}")
                    print(f"  - Agent1历史一致性: {self.agent4.historical_accuracy['agent1']:.4f}")
                    print(f"  - Agent2历史一致性: {self.agent4.historical_accuracy['agent2']:.4f}")
                    print(f"  - Agent3历史一致性: {self.agent4.historical_accuracy['agent3']:.4f}")
                    
            except Exception as e:
                if self.verbose:
                    print(f"[WARN] 一致性计算失败: {e}")
                consensus_info = {}
        
        return {
            'anomaly_nodes': final_result['anomaly_nodes'],
            'anomaly_types': final_result['anomaly_types'],
            'confidence_scores': final_result['confidence_scores'],
            'agent_results': {
                'agent1': result1,
                'agent2': result2,
                'agent3': result3
            },
            'consensus': consensus_info  # 新增：一致性信息（无监督评估）
        }


if __name__ == "__main__":
    """
    模块一使用示例（恢复到原始逻辑 + Top-K/Top-% 后处理）
    """
    # 使用相对路径（自动计算，无需手动指定）
    preprocessor = DataPreprocessor(
        data_path=None  # None表示使用相对路径（自动从当前文件位置计算）
    )
    print(f"数据路径: {preprocessor.data_path}")
    
    temporal_data = preprocessor.prepare_temporal_data(
        start_year=2022,
        start_quarter=1,
        num_quarters=3
    )
    
    # 初始化多智能体检测器：
    # - 使用改进的Agent1（min_degree, min_confidence过滤）
    # - 使用优化的Agent2（历史数据持久化，降低工作门槛）
    # - 使用优化的Agent3（支持部分缺失的评级数据）
    # - 使用 Top-% = 5% 的后处理（即大约选取 5% 的节点作为异常）
    detector = MultiAgentDetector(
        # Agent1 参数（结构异常检测）
        degree_change_threshold=1.0,        # 从0.5提高到1.0（翻倍才认为是异常，更严格）
        neighbor_overlap_threshold=0.25,    # 从0.3降低到0.25（更严格的邻居变化要求）
        min_degree=3,                        # 从2提高到3（过滤更多小度数节点，减少噪声）
        min_confidence=0.6,                  # 从0.3提高到0.6（更高置信度要求，减少误报）

        # Agent2 / Agent3 参数（保持不变）
        correlation_deviation_sigma=2.0,
        rating_jump_threshold=2,
        financial_improvement_threshold=0.10,

        # 融合与输出控制
        top_k=None,          # 也可以设为具体数值，比如 300
        top_percent=0.20,    # 修复：从0.10提高到0.20（20%），减少漏报
        agent2_history_file="agent2_history.pkl",  # Agent2历史数据文件（跨运行保持）
        verbose=True         # 输出详细检测信息
    )
    
    # #region agent log
    import json
    try:
        with open(r'c:\Users\33193\Desktop\卷p\项目\.cursor\debug.log', 'a', encoding='utf-8') as f:
            f.write(json.dumps({
                'sessionId': 'debug-session',
                'runId': 'run1',
                'hypothesisId': 'E',
                'location': 'module1_agent_detection_new.py:783',
                'message': 'Extracting ratings from temporal_data',
                'data': {
                    'temporal_data_keys': list(temporal_data.keys()),
                    'ratings_key_exists': 'ratings' in temporal_data,
                    'ratings_list_key_exists': 'ratings_list' in temporal_data,
                    'ratings_type': type(temporal_data.get('ratings')).__name__ if temporal_data.get('ratings') is not None else None,
                    'ratings_len': len(temporal_data.get('ratings')) if temporal_data.get('ratings') is not None else None
                },
                'timestamp': int(__import__('time').time() * 1000)
            }) + '\n')
    except: pass
    # #endregion
    
    # 从temporal_data中获取三个季度的评级数据（如果存在）
    # 注意：prepare_temporal_data返回的键是'ratings'，是一个列表，包含3个季度的评级数据
    ratings_list = temporal_data.get('ratings', [])
    if ratings_list is not None and len(ratings_list) >= 3:
        ratings_t_minus_2 = ratings_list[0]  # t-2季度
        ratings_t_minus_1 = ratings_list[1]  # t-1季度
        ratings_t = ratings_list[2]          # t季度
    else:
        # 如果没有完整的评级历史，则退化为仅使用当前季度
        ratings_t_minus_2 = None
        ratings_t_minus_1 = None
        ratings_t = ratings_list[0] if ratings_list is not None and len(ratings_list) > 0 else None

    # 加载节点名称（用于危机标签匹配）
    try:
        node_df, _ = preprocessor.load_single_quarter_data(2023, 4)
        node_names = node_df.get('index', node_df.index).tolist() if 'index' in node_df.columns else None
    except:
        node_names = None
    
    results = detector.detect_anomalies(
        node_features_t_minus_2=temporal_data['node_features'][0],
        node_features_t_minus_1=temporal_data['node_features'][1],
        node_features_t=temporal_data['node_features'][2],
        adj_t_minus_2=temporal_data['adjacency_matrices'][0],
        adj_t_minus_1=temporal_data['adjacency_matrices'][1],
        adj_t=temporal_data['adjacency_matrices'][2],
        node_ids=temporal_data['node_ids'],
        feature_group_indices=preprocessor.feature_group_indices,
        ratings_t_minus_2=ratings_t_minus_2,
        ratings_t_minus_1=ratings_t_minus_1,
        ratings_t=ratings_t,
        current_year=2022,  # 修复：应该与start_year一致
        current_quarter=1,  # 修复：应该与start_quarter一致
        node_names=node_names,
        compute_rewards=True  # 启用奖励计算和权重更新
    )
    
    print(f"最终检测到 {len(results['anomaly_nodes'])} 个异常节点")
    print(f"异常类型分布: {pd.Series(results['anomaly_types']).value_counts().to_dict() if results['anomaly_types'] else {}}")

    # 将最终异常结果保存为 CSV，便于后续分析
    if results['anomaly_nodes']:
        df_out = pd.DataFrame({
            "node_id": [temporal_data['node_ids'][i] for i in results['anomaly_nodes']],
            "node_index": results['anomaly_nodes'],
            "anomaly_type": results['anomaly_types'],
            "confidence": results['confidence_scores'],
        })
        df_out.to_csv("module1_anomalies.csv", index=False, encoding="utf-8-sig")
        print("已将异常结果保存到 module1_anomalies.csv")
    else:
        print("未检测到异常节点，未生成 CSV。")

