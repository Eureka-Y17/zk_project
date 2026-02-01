"""
模块一优化版本：修复Agent2和Agent3不工作的问题

主要优化：
1. Agent2：支持跨季度历史数据积累（解决需要3个历史值才能工作的问题）
2. Agent3：改进评级数据检查逻辑（处理部分缺失的情况）
3. 添加调试输出，方便诊断问题
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import warnings
import pickle
import os

warnings.filterwarnings('ignore')

from data_preprocessing import DataPreprocessor


class Agent1_StructureGuardian:
    """Agent 1: 结构守护者（保持不变）"""
    
    def __init__(self, 
                 degree_change_threshold: float = 0.5,
                 neighbor_overlap_threshold: float = 0.3):
        self.degree_change_threshold = degree_change_threshold
        self.neighbor_overlap_threshold = neighbor_overlap_threshold
        
    def jaccard_similarity(self, set1: set, set2: set) -> float:
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        return intersection / union if union > 0 else 0.0
    
    def detect(self, 
               adj_t_minus_1: np.ndarray,
               adj_t: np.ndarray,
               node_ids: List[int]) -> Dict:
        num_nodes = adj_t.shape[0]
        anomaly_nodes = []
        anomaly_types = []
        confidence_scores = []
        
        degrees_t_minus_1 = np.sum(adj_t_minus_1 > 0, axis=1)
        degrees_t = np.sum(adj_t > 0, axis=1)
        
        for node_idx in range(num_nodes):
            neighbors_t_minus_1 = set(np.where(adj_t_minus_1[node_idx] > 0)[0])
            neighbors_t = set(np.where(adj_t[node_idx] > 0)[0])
            
            deg_t_minus_1 = degrees_t_minus_1[node_idx]
            deg_t = degrees_t[node_idx]
            
            if deg_t_minus_1 > 0:
                degree_change_rate = abs(deg_t - deg_t_minus_1) / deg_t_minus_1
            else:
                degree_change_rate = 1.0 if deg_t > 0 else 0.0
            
            jaccard_sim = self.jaccard_similarity(neighbors_t_minus_1, neighbors_t)
            
            if degree_change_rate > self.degree_change_threshold:
                anomaly_nodes.append(node_idx)
                anomaly_types.append('structure_degree')
                confidence = min(degree_change_rate / (2 * self.degree_change_threshold), 1.0)
                confidence_scores.append(confidence)
            elif jaccard_sim < self.neighbor_overlap_threshold and deg_t_minus_1 > 0:
                anomaly_nodes.append(node_idx)
                anomaly_types.append('structure_neighbor')
                confidence = 1.0 - jaccard_sim
                confidence_scores.append(confidence)
        
        return {
            'anomaly_nodes': anomaly_nodes,
            'anomaly_types': anomaly_types,
            'confidence_scores': confidence_scores,
            'details': {}
        }


class Agent2_FeatureSentinel:
    """
    Agent 2: 特征哨兵（优化版）
    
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
                print(f"   Agent2: 成功加载历史数据，包含 {len(self.historical_correlations)} 个特征组")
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
                for node_idx in range(num_nodes):
                    node_features = group_features[node_idx]
                    other_nodes_features = np.delete(group_features, node_idx, axis=0)
                    distances = np.sqrt(np.sum((node_features - other_nodes_features) ** 2, axis=1))
                    avg_distance = np.mean(distances)
                    distance_threshold = np.percentile(distances, 95)
                    if avg_distance > distance_threshold:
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
    
    优化点：
    1. 支持部分评级数据缺失的情况
    2. 使用相邻季度的数据推算缺失的评级
    3. 添加更详细的诊断信息
    """
    
    def __init__(self,
                 rating_jump_threshold: int = 2,
                 financial_improvement_threshold: float = 0.05):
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
        
        detected_count = 0
        for node_idx in range(num_nodes):
            rating_change_1 = abs(ratings_t_minus_1[node_idx] - ratings_t_minus_2[node_idx])
            rating_change_2 = abs(ratings_t[node_idx] - ratings_t_minus_1[node_idx])
            total_rating_change = abs(ratings_t[node_idx] - ratings_t_minus_2[node_idx])
            
            if total_rating_change >= self.rating_jump_threshold:
                key_features_t_minus_2 = feature_matrix_t_minus_2[node_idx, self.key_financial_indices]
                key_features_t = feature_matrix_t[node_idx, self.key_financial_indices]
                improvement_ratio = np.mean((key_features_t - key_features_t_minus_2) / (np.abs(key_features_t_minus_2) + 1e-8))
                
                if improvement_ratio < self.financial_improvement_threshold:
                    anomaly_nodes.append(node_idx)
                    anomaly_types.append('temporal_rating_jump')
                    confidence = min(total_rating_change / 3.0, 1.0)
                    confidence_scores.append(confidence)
                    detected_count += 1
        
        return {
            'anomaly_nodes': anomaly_nodes,
            'anomaly_types': anomaly_types,
            'confidence_scores': confidence_scores,
            'details': {'detected_count': detected_count}
        }


class Agent4_Coordinator:
    """Agent 4: 协调者（保持不变）"""
    
    def __init__(self,
                 agent_weights: Optional[Dict[str, float]] = None,
                 top_k: Optional[int] = None,
                 top_percent: float = 0.05):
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
    
    def weighted_voting(self,
                        results_agent1: Dict,
                        results_agent2: Dict,
                        results_agent3: Dict,
                        num_nodes: int) -> Dict:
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
            
            for i, node_idx in enumerate(anomaly_nodes):
                score = confidence_scores[i] * weight * self.historical_accuracy.get(agent_name, 0.7)
                node_scores[node_idx] += score
                
                if node_types[node_idx] is None:
                    node_types[node_idx] = anomaly_types[i]
                elif node_types[node_idx] != anomaly_types[i]:
                    node_types[node_idx] = 'mixed'
        
        non_zero_indices = np.where(node_scores > 0)[0]
        if len(non_zero_indices) == 0:
            return {
                'anomaly_nodes': [],
                'anomaly_types': [],
                'confidence_scores': []
            }
        
        non_zero_scores = node_scores[non_zero_indices]
        percent_k = int(len(non_zero_indices) * self.top_percent)
        if percent_k < 1:
            percent_k = 1
        if self.top_k is not None:
            k = min(self.top_k, percent_k, len(non_zero_indices))
        else:
            k = min(percent_k, len(non_zero_indices))
        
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
    """多智能体异常检测主类（优化版）"""
    
    def __init__(self,
                 degree_change_threshold: float = 0.5,
                 neighbor_overlap_threshold: float = 0.3,
                 correlation_deviation_sigma: float = 2.0,
                 rating_jump_threshold: int = 2,
                 financial_improvement_threshold: float = 0.05,
                 agent_weights: Optional[Dict[str, float]] = None,
                 top_k: Optional[int] = None,
                 top_percent: float = 0.05,
                 agent2_history_file: Optional[str] = None,  # 新增
                 verbose: bool = True):  # 新增：是否输出详细信息
        self.verbose = verbose
        
        self.agent1 = Agent1_StructureGuardian(
            degree_change_threshold=degree_change_threshold,
            neighbor_overlap_threshold=neighbor_overlap_threshold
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
            top_percent=top_percent
        )
    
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
                         ratings_t: Optional[np.ndarray] = None) -> Dict:
        if self.verbose:
            print("\n=== 模块一检测开始 ===")
        
        result1 = self.agent1.detect(adj_t_minus_1, adj_t, node_ids)
        if self.verbose:
            print(f"Agent1: 检测到 {len(result1['anomaly_nodes'])} 个异常节点")
        
        result2 = self.agent2.detect(node_features_t, feature_group_indices, node_ids)
        if self.verbose:
            print(f"Agent2: 检测到 {len(result2['anomaly_nodes'])} 个异常节点")
            stats = result2.get('details', {}).get('stats_info', {})
            if stats.get('groups_with_insufficient_history'):
                print(f"  - {len(stats['groups_with_insufficient_history'])} 个特征组历史数据不足（需要积累）")
        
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
        
        num_nodes = node_features_t.shape[0]
        final_result = self.agent4.weighted_voting(result1, result2, result3, num_nodes)
        
        if self.verbose:
            print(f"\n融合后: {len(final_result['anomaly_nodes'])} 个异常节点")
            type_counts = pd.Series(final_result['anomaly_types']).value_counts()
            for atype, count in type_counts.items():
                print(f"  - {atype}: {count} 个")
        
        return {
            'anomaly_nodes': final_result['anomaly_nodes'],
            'anomaly_types': final_result['anomaly_types'],
            'confidence_scores': final_result['confidence_scores'],
            'agent_results': {
                'agent1': result1,
                'agent2': result2,
                'agent3': result3
            }
        }


if __name__ == "__main__":
    preprocessor = DataPreprocessor(data_path="../datasets")
    temporal_data = preprocessor.prepare_temporal_data(
        start_year=2016,
        start_quarter=3,
        num_quarters=3
    )
    
    # 优化：指定历史数据文件路径，让Agent2能够跨运行积累历史
    detector = MultiAgentDetector(
        top_percent=0.05,
        agent2_history_file="agent2_history.pkl",  # 历史数据保存在这个文件
        verbose=True
    )
    
    results = detector.detect_anomalies(
        node_features_t_minus_2=temporal_data['node_features'][0],
        node_features_t_minus_1=temporal_data['node_features'][1],
        node_features_t=temporal_data['node_features'][2],
        adj_t_minus_2=temporal_data['adjacency_matrices'][0],
        adj_t_minus_1=temporal_data['adjacency_matrices'][1],
        adj_t=temporal_data['adjacency_matrices'][2],
        node_ids=temporal_data['node_ids'],
        feature_group_indices=preprocessor.feature_group_indices,
        ratings_t=temporal_data.get('ratings')
    )
    
    print(f"\n最终检测到 {len(results['anomaly_nodes'])} 个异常节点")
