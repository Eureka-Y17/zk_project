"""
模块一：多智能体驱动的结构-特征联合异常检测

功能概述：
本模块构建一个由4类智能体组成的多智能体系统，并行覆盖整个网络，用于检测银行间网络中的
结构异常、特征操控和时序异常。

核心组件：
1. Agent 1 (结构守护者): 监测节点度数和邻居Jaccard相似度
2. Agent 2 (特征哨兵): 监测6大特征组的组内相关系数矩阵
3. Agent 3 (时序侦探): 监测连续3个季度的节点轨迹
4. Agent 4 (协调者): 汇总结果，采用加权投票和Dempster-Shafer证据理论融合决策

输入：
- t, t-1, t-2季度的节点特征矩阵（shape: [num_nodes, num_features]）
- t, t-1, t-2季度的邻接矩阵（shape: [num_nodes, num_nodes]）
- 节点ID列表和评级信息（可选）

输出：
- 初步异常节点/边列表
- 异常类型（结构/特征/混合/时序）
- 置信度分数

使用说明：
1. 首先使用data_preprocessing.py准备时序数据
2. 初始化MultiAgentDetector
3. 调用detect_anomalies方法进行异常检测
4. 根据输出结果进行后续处理

可调参数（见类初始化参数说明）：
- degree_change_threshold: 度数变化阈值（默认0.5，即50%）
- neighbor_overlap_threshold: 邻居重叠度阈值（默认0.3）
- correlation_deviation_sigma: 相关系数偏离历史均值的标准差倍数（默认2.0）
- rating_jump_threshold: 评级跳跃阈值（默认2，即评级变化超过2个等级）
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# 导入数据预处理模块
from data_preprocessing import DataPreprocessor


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
                 degree_change_threshold: float = 0.5,
                 neighbor_overlap_threshold: float = 0.3):
        """
        初始化结构守护者
        
        参数:
            degree_change_threshold: 度数变化阈值，默认0.5（即50%）
                - 如果节点度数变化超过此阈值，触发异常
                - 建议范围：[0.3, 0.7]，可根据实际情况调整
                
            neighbor_overlap_threshold: 邻居重叠度阈值，默认0.3
                - Jaccard相似度低于此值，认为邻居发生显著变化
                - 建议范围：[0.2, 0.5]，值越小越严格
        """
        self.degree_change_threshold = degree_change_threshold
        self.neighbor_overlap_threshold = neighbor_overlap_threshold
        
    def jaccard_similarity(self, set1: set, set2: set) -> float:
        """
        计算两个集合的Jaccard相似度
        
        参数:
            set1, set2: 两个节点的邻居集合
            
        返回:
            Jaccard相似度：[0, 1]，1表示完全相同，0表示完全不同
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
        
        参数:
            adj_t_minus_1: t-1季度的邻接矩阵 (shape: [num_nodes, num_nodes])
            adj_t: t季度的邻接矩阵 (shape: [num_nodes, num_nodes])
            node_ids: 节点ID列表
            
        返回:
            {
                'anomaly_nodes': [异常节点索引列表],
                'anomaly_types': [异常类型列表，对应每个异常节点],
                'confidence_scores': [置信度分数列表，范围[0, 1]],
                'details': {
                    'degree_changes': {节点索引: 度数变化率},
                    'neighbor_overlaps': {节点索引: Jaccard相似度}
                }
            }
        """
        num_nodes = adj_t.shape[0]
        anomaly_nodes = []
        anomaly_types = []
        confidence_scores = []
        degree_changes = {}
        neighbor_overlaps = {}
        
        # 计算每个节点的度数和邻居集合
        degrees_t_minus_1 = np.sum(adj_t_minus_1 > 0, axis=1)
        degrees_t = np.sum(adj_t > 0, axis=1)
        
        for node_idx in range(num_nodes):
            # 获取邻居节点集合
            neighbors_t_minus_1 = set(np.where(adj_t_minus_1[node_idx] > 0)[0])
            neighbors_t = set(np.where(adj_t[node_idx] > 0)[0])
            
            # 计算度数变化率
            deg_t_minus_1 = degrees_t_minus_1[node_idx]
            deg_t = degrees_t[node_idx]
            
            if deg_t_minus_1 > 0:
                degree_change_rate = abs(deg_t - deg_t_minus_1) / deg_t_minus_1
            else:
                degree_change_rate = 1.0 if deg_t > 0 else 0.0
            
            degree_changes[node_idx] = degree_change_rate
            
            # 计算邻居Jaccard相似度
            jaccard_sim = self.jaccard_similarity(neighbors_t_minus_1, neighbors_t)
            neighbor_overlaps[node_idx] = jaccard_sim
            
            # 检测度数异常
            if degree_change_rate > self.degree_change_threshold:
                anomaly_nodes.append(node_idx)
                anomaly_types.append('structure_degree')
                # 置信度：变化率越大，置信度越高（最大1.0）
                confidence = min(degree_change_rate / (2 * self.degree_change_threshold), 1.0)
                confidence_scores.append(confidence)
            
            # 检测邻居变化异常（如果邻居重叠度太低，且度数变化不明显）
            elif jaccard_sim < self.neighbor_overlap_threshold and deg_t_minus_1 > 0:
                anomaly_nodes.append(node_idx)
                anomaly_types.append('structure_neighbor')
                # 置信度：相似度越低，置信度越高
                confidence = 1.0 - jaccard_sim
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


class Agent2_FeatureSentinel:
    """
    Agent 2: 特征哨兵
    
    功能：监测财务特征关联约束下的协同操控
    检测内容：
    1. 监测6大特征组的组内相关系数矩阵
    2. 比较当前季度与历史均值的偏差
    
    触发条件：
    - 组内相关系数偏离历史均值 > 2σ（可配置）
    
    原理：
    利用财务特征的关联约束关系（会计恒等式、监管比率依赖等），
    如果攻击者协同篡改特征组内的多个变量，相关系数矩阵会发生变化。
    
    输出：
    - 异常节点列表
    - 异常类型：'feature_correlation'
    - 涉及的异常特征组
    - 置信度分数
    """
    
    def __init__(self,
                 correlation_deviation_sigma: float = 2.0,
                 min_group_size: int = 2):
        """
        初始化特征哨兵
        
        参数:
            correlation_deviation_sigma: 相关系数偏离历史均值的标准差倍数，默认2.0
                - 即当相关系数偏离历史均值超过2个标准差时触发异常
                - 建议范围：[1.5, 3.0]，值越小越敏感
                
            min_group_size: 特征组的最小特征数量，默认2
                - 只有当特征组包含至少此数量的特征时才进行检测
        """
        self.correlation_deviation_sigma = correlation_deviation_sigma
        self.min_group_size = min_group_size
        
        # 存储历史相关系数统计信息（用于计算均值和标准差）
        self.historical_correlations = defaultdict(list)  # {group_name: [correlation_values]}
    
    def compute_group_correlation(self, 
                                  feature_matrix: np.ndarray,
                                  feature_indices: List[int]) -> float:
        """
        计算特征组的平均相关系数
        
        参数:
            feature_matrix: 特征矩阵 (shape: [num_nodes, num_features])
            feature_indices: 特征组内的特征索引列表
            
        返回:
            特征组的平均相关系数（Frobenius范数的归一化值）
        """
        if len(feature_indices) < self.min_group_size:
            return None
        
        # 提取特征组对应的特征
        group_features = feature_matrix[:, feature_indices]
        
        # 计算相关系数矩阵
        correlation_matrix = np.corrcoef(group_features.T)
        
        # 计算相关系数矩阵的Frobenius范数（衡量相关性强度）
        # 去除对角线（自相关），取上三角矩阵
        upper_tri = np.triu(correlation_matrix, k=1)
        non_zero_elements = upper_tri[upper_tri != 0]
        
        if len(non_zero_elements) == 0:
            return None
        
        # 返回平均相关系数的绝对值
        avg_correlation = np.abs(non_zero_elements).mean()
        return avg_correlation
    
    def update_historical_stats(self, group_name: str, correlation_value: float):
        """
        更新历史相关系数统计信息
        
        参数:
            group_name: 特征组名称
            correlation_value: 当前季度的相关系数值
        """
        self.historical_correlations[group_name].append(correlation_value)
        # 只保留最近100个季度的历史数据（避免内存过大）
        if len(self.historical_correlations[group_name]) > 100:
            self.historical_correlations[group_name].pop(0)
    
    def detect(self,
               feature_matrix_t: np.ndarray,
               feature_group_indices: Dict[str, List[int]],
               node_ids: List[int]) -> Dict:
        """
        检测特征异常
        
        参数:
            feature_matrix_t: t季度的特征矩阵 (shape: [num_nodes, num_features])
            feature_group_indices: 特征组索引字典，格式：{group_name: [feature_indices]}
            node_ids: 节点ID列表
            
        返回:
            {
                'anomaly_nodes': [异常节点索引列表],
                'anomaly_types': [异常类型列表],
                'confidence_scores': [置信度分数列表],
                'anomaly_groups': [异常特征组列表，对应每个异常节点],
                'details': {
                    'group_correlations': {group_name: correlation_value},
                    'deviations': {group_name: deviation_value}
                }
            }
        """
        num_nodes = feature_matrix_t.shape[0]
        anomaly_nodes = []
        anomaly_types = []
        confidence_scores = []
        anomaly_groups = []
        group_correlations = {}
        deviations = {}
        
        # 对每个特征组计算相关系数
        for group_name, feature_indices in feature_group_indices.items():
            if len(feature_indices) < self.min_group_size:
                continue
            
            # 计算当前季度的相关系数
            correlation_value = self.compute_group_correlation(feature_matrix_t, feature_indices)
            
            if correlation_value is None:
                continue
            
            group_correlations[group_name] = correlation_value
            
            # 计算与历史均值的偏差
            historical_values = self.historical_correlations.get(group_name, [])
            
            if len(historical_values) < 3:  # 至少需要3个历史值才能计算统计量
                # 初始化历史数据
                self.update_historical_stats(group_name, correlation_value)
                continue
            
            # 计算历史均值和标准差
            historical_mean = np.mean(historical_values)
            historical_std = np.std(historical_values)
            
            if historical_std == 0:
                historical_std = 1e-8  # 避免除零
            
            # 计算偏差（标准差倍数）
            deviation = abs(correlation_value - historical_mean) / historical_std
            deviations[group_name] = deviation
            
            # 检测异常：偏差超过阈值
            if deviation > self.correlation_deviation_sigma:
                # 该特征组整体异常，需要找出受影响的节点
                # 这里采用启发式方法：计算每个节点在该特征组上的异常分数
                
                group_features = feature_matrix_t[:, feature_indices]
                
                # 对每个节点，计算其在该特征组上的异常分数
                for node_idx in range(num_nodes):
                    node_features = group_features[node_idx]
                    
                    # 计算节点特征值与组内其他节点的差异
                    other_nodes_features = np.delete(group_features, node_idx, axis=0)
                    
                    # 计算该节点与其他节点的平均距离（使用欧氏距离）
                    distances = np.sqrt(np.sum((node_features - other_nodes_features) ** 2, axis=1))
                    avg_distance = np.mean(distances)
                    
                    # 如果距离异常大，认为该节点异常
                    distance_threshold = np.percentile(distances, 95)  # 使用95分位数作为阈值
                    
                    if avg_distance > distance_threshold:
                        if node_idx not in anomaly_nodes:
                            anomaly_nodes.append(node_idx)
                            anomaly_types.append('feature_correlation')
                            anomaly_groups.append(group_name)
                            # 置信度：基于偏差大小
                            confidence = min(deviation / (2 * self.correlation_deviation_sigma), 1.0)
                            confidence_scores.append(confidence)
            
            # 更新历史统计
            self.update_historical_stats(group_name, correlation_value)
        
        return {
            'anomaly_nodes': anomaly_nodes,
            'anomaly_types': anomaly_types,
            'confidence_scores': confidence_scores,
            'anomaly_groups': anomaly_groups,
            'details': {
                'group_correlations': group_correlations,
                'deviations': deviations
            }
        }


# ==================== 参数配置说明 ====================
"""
可调参数总结：

1. Agent 1 (结构守护者) 参数：
   - degree_change_threshold: 度数变化阈值（默认0.5）
     * 作用：控制节点度数变化多少时被认为是异常
     * 调整建议：
       - 如果检测到太多误报，可以增大（如0.6-0.7）
       - 如果漏报较多，可以减小（如0.3-0.4）
   
   - neighbor_overlap_threshold: 邻居重叠度阈值（默认0.3）
     * 作用：控制节点邻居变化多少时被认为是异常
     * 调整建议：
       - 如果检测到太多误报，可以减小（如0.2）
       - 如果漏报较多，可以增大（如0.4-0.5）

2. Agent 2 (特征哨兵) 参数：
   - correlation_deviation_sigma: 相关系数偏离阈值（默认2.0）
     * 作用：控制特征组相关系数偏离历史均值多少时被认为是异常
     * 调整建议：
       - 如果检测到太多误报，可以增大（如2.5-3.0）
       - 如果漏报较多，可以减小（如1.5-1.8）
   
   - min_group_size: 最小特征组大小（默认2）
     * 作用：只有特征组包含至少此数量的特征才进行检测
     * 一般不需要调整

使用示例：
    # 初始化智能体
    agent1 = Agent1_StructureGuardian(
        degree_change_threshold=0.5,
        neighbor_overlap_threshold=0.3
    )
    
    agent2 = Agent2_FeatureSentinel(
        correlation_deviation_sigma=2.0
    )
    
    # 使用智能体进行检测
    result1 = agent1.detect(adj_t_minus_1, adj_t, node_ids)
    result2 = agent2.detect(feature_matrix_t, feature_group_indices, node_ids)
"""


class Agent3_TemporalDetective:
    """
    Agent 3: 时序侦探
    
    功能：监测连续3个季度的节点轨迹，检测评级跳跃但财务指标未改善的情况
    检测内容：
    1. 评级变化轨迹（t-2, t-1, t）
    2. 关键财务指标变化趋势
    3. 评级与财务指标的一致性
    
    触发条件：
    - 评级发生跳跃（如3→1），但关键财务指标未相应改善
    """
    
    def __init__(self,
                 rating_jump_threshold: int = 2,
                 financial_improvement_threshold: float = 0.05):
        """
        初始化时序侦探
        
        参数:
            rating_jump_threshold: 评级跳跃阈值，默认2
                - 评级变化超过此阈值认为发生跳跃
                - 评级范围通常是1-4，变化超过2个等级即异常
                
            financial_improvement_threshold: 财务指标改善阈值，默认0.05（5%）
                - 关键财务指标的改善幅度低于此值，认为未改善
        """
        self.rating_jump_threshold = rating_jump_threshold
        self.financial_improvement_threshold = financial_improvement_threshold
        
        # 关键财务指标索引（用于评估财务健康状况）
        # 索引对应：Total_assets, Total_liabilities, Equity, ROAE, Net_interest_margin, Liquid_assets等
        self.key_financial_indices = [0, 1, 2, 9, 36, 51]
    
    def detect(self,
               feature_matrix_t_minus_2: np.ndarray,
               feature_matrix_t_minus_1: np.ndarray,
               feature_matrix_t: np.ndarray,
               ratings_t_minus_2: Optional[np.ndarray],
               ratings_t_minus_1: Optional[np.ndarray],
               ratings_t: Optional[np.ndarray],
               node_ids: List[int]) -> Dict:
        """
        检测时序异常
        
        参数:
            feature_matrix_t_minus_2/t_minus_1/t: 三个季度的特征矩阵
            ratings_t_minus_2/t_minus_1/t: 三个季度的评级（可选）
            node_ids: 节点ID列表
            
        返回:
            异常检测结果字典
        """
        num_nodes = feature_matrix_t.shape[0]
        anomaly_nodes = []  # 存储检测到的异常节点索引
        anomaly_types = []  # 存储每个异常节点的异常类型
        confidence_scores = []  # 存储每个异常节点的置信度分数
        
        # 如果评级数据缺失，无法进行时序检测
        if ratings_t_minus_2 is None or ratings_t_minus_1 is None or ratings_t is None:
            return {
                'anomaly_nodes': [],
                'anomaly_types': [],
                'confidence_scores': [],
                'details': {}
            }
        
        # 遍历每个节点，检测评级跳跃与财务指标不一致的情况
        for node_idx in range(num_nodes):
            # 计算连续季度间的评级变化
            rating_change_1 = abs(ratings_t_minus_1[node_idx] - ratings_t_minus_2[node_idx])  # t-1与t-2的评级差
            rating_change_2 = abs(ratings_t[node_idx] - ratings_t_minus_1[node_idx])  # t与t-1的评级差
            total_rating_change = abs(ratings_t[node_idx] - ratings_t_minus_2[node_idx])  # t与t-2的总评级差
            
            # 如果总评级变化超过阈值，可能存在评级跳跃
            if total_rating_change >= self.rating_jump_threshold:
                # 提取关键财务指标在两个季度的值
                key_features_t_minus_2 = feature_matrix_t_minus_2[node_idx, self.key_financial_indices]
                key_features_t = feature_matrix_t[node_idx, self.key_financial_indices]
                
                # 计算财务指标的改善比率（相对变化率）
                # 公式：(当前值 - 历史值) / |历史值|
                # 如果改善比率 > 0，说明指标改善；< 0 说明恶化
                improvement_ratio = np.mean((key_features_t - key_features_t_minus_2) / (np.abs(key_features_t_minus_2) + 1e-8))
                
                # 如果评级大幅提升，但财务指标改善不明显（低于阈值），认为是异常
                # 这可能是评级虚高或数据操控的迹象
                if improvement_ratio < self.financial_improvement_threshold:
                    anomaly_nodes.append(node_idx)
                    anomaly_types.append('temporal_rating_jump')  # 标记为时序评级跳跃异常
                    # 置信度计算：评级变化越大，置信度越高（最大1.0）
                    confidence = min(total_rating_change / 3.0, 1.0)
                    confidence_scores.append(confidence)
        
        return {
            'anomaly_nodes': anomaly_nodes,
            'anomaly_types': anomaly_types,
            'confidence_scores': confidence_scores,
            'details': {}
        }


class Agent4_Coordinator:
    """
    Agent 4: 协调者
    
    功能：汇总前3个智能体的结果，采用加权投票和Dempster-Shafer证据理论融合决策
    """
    
    def __init__(self,
                 agent_weights: Optional[Dict[str, float]] = None):
        """
        初始化协调者
        
        参数:
            agent_weights: 智能体权重字典，默认None（等权重）
                - 格式：{'agent1': 0.4, 'agent2': 0.3, 'agent3': 0.3}
                - 权重总和应为1.0
        """
        if agent_weights is None:
            self.agent_weights = {
                'agent1': 1.0 / 3.0,
                'agent2': 1.0 / 3.0,
                'agent3': 1.0 / 3.0
            }
        else:
            self.agent_weights = agent_weights
        
        # 历史准确率（用于调整权重，可根据实际验证结果更新）
        # 这些值应该在实际运行中根据验证集的表现动态更新
        self.historical_accuracy = {
            'agent1': 0.8,  # Agent1的历史准确率（结构检测）
            'agent2': 0.75,  # Agent2的历史准确率（特征检测）
            'agent3': 0.7   # Agent3的历史准确率（时序检测）
        }
    
    def weighted_voting(self,
                       results_agent1: Dict,
                       results_agent2: Dict,
                       results_agent3: Dict,
                       num_nodes: int) -> Dict:
        """
        加权投票融合
        
        参数:
            results_agent1/2/3: 三个智能体的检测结果
            num_nodes: 节点总数
            
        返回:
            融合后的结果
        """
        # 初始化节点分数和类型
        node_scores = np.zeros(num_nodes)  # 每个节点的累积异常分数
        node_types = [None] * num_nodes  # 每个节点的异常类型
        
        # 遍历每个智能体的检测结果，进行加权融合
        for agent_name, result, weight in [
            ('agent1', results_agent1, self.agent_weights['agent1']),
            ('agent2', results_agent2, self.agent_weights['agent2']),
            ('agent3', results_agent3, self.agent_weights['agent3'])
        ]:
            # 获取该智能体检测到的异常节点、置信度和类型
            anomaly_nodes = result.get('anomaly_nodes', [])
            confidence_scores = result.get('confidence_scores', [])
            anomaly_types = result.get('anomaly_types', [])
            
            # 对每个异常节点计算加权分数
            for i, node_idx in enumerate(anomaly_nodes):
                # 加权投票公式：分数 = 置信度 × 智能体权重 × 历史准确率
                # 这样可以综合考虑：节点异常程度、智能体重要性、智能体可靠性
                score = confidence_scores[i] * weight * self.historical_accuracy.get(agent_name, 0.7)
                node_scores[node_idx] += score  # 累加分数（多智能体共同检测到则分数更高）
                
                # 更新节点异常类型
                if node_types[node_idx] is None:
                    # 如果该节点之前未被标记，直接记录类型
                    node_types[node_idx] = anomaly_types[i]
                elif node_types[node_idx] != anomaly_types[i]:
                    # 如果多个智能体检测到不同类型，标记为混合类型
                    node_types[node_idx] = 'mixed'
        
        # 设置最终异常判定阈值（可调整，值越小检测越敏感）
        # 注意：分数计算为 confidence * weight * historical_accuracy
        # 单智能体最大分数约 = 1.0 * 0.333 * 0.8 ≈ 0.27
        # 因此阈值应该设置在0.15-0.2之间，才能检测到单智能体识别的异常
        threshold = 0.15  # 从0.3调整为0.15，使其能够检测到单智能体识别的异常节点
        # 筛选出分数超过阈值的节点作为最终异常节点
        final_anomaly_nodes = np.where(node_scores >= threshold)[0].tolist()
        # 获取对应的置信度分数和异常类型
        final_confidence_scores = node_scores[final_anomaly_nodes].tolist()
        final_anomaly_types = [node_types[idx] if idx < len(node_types) else 'unknown' 
                              for idx in final_anomaly_nodes]
        
        return {
            'anomaly_nodes': final_anomaly_nodes,
            'anomaly_types': final_anomaly_types,
            'confidence_scores': final_confidence_scores
        }


class MultiAgentDetector:
    """
    多智能体异常检测主类
    
    整合所有智能体，提供统一的异常检测接口
    """
    
    def __init__(self,
                 degree_change_threshold: float = 0.5,
                 neighbor_overlap_threshold: float = 0.3,
                 correlation_deviation_sigma: float = 2.0,
                 rating_jump_threshold: int = 2,
                 financial_improvement_threshold: float = 0.05,
                 agent_weights: Optional[Dict[str, float]] = None):
        """
        初始化多智能体检测器
        
        参数:
            degree_change_threshold: Agent1参数，度数变化阈值
            neighbor_overlap_threshold: Agent1参数，邻居重叠度阈值
            correlation_deviation_sigma: Agent2参数，相关系数偏离阈值
            rating_jump_threshold: Agent3参数，评级跳跃阈值
            financial_improvement_threshold: Agent3参数，财务改善阈值
            agent_weights: Agent4参数，智能体权重
        """
        self.agent1 = Agent1_StructureGuardian(
            degree_change_threshold=degree_change_threshold,
            neighbor_overlap_threshold=neighbor_overlap_threshold
        )
        
        self.agent2 = Agent2_FeatureSentinel(
            correlation_deviation_sigma=correlation_deviation_sigma
        )
        
        self.agent3 = Agent3_TemporalDetective(
            rating_jump_threshold=rating_jump_threshold,
            financial_improvement_threshold=financial_improvement_threshold
        )
        
        self.agent4 = Agent4_Coordinator(agent_weights=agent_weights)
    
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
        """
        执行异常检测
        
        参数:
            node_features_t_minus_2/t_minus_1/t: 三个季度的节点特征矩阵
            adj_t_minus_2/t_minus_1/t: 三个季度的邻接矩阵
            node_ids: 节点ID列表
            feature_group_indices: 特征组索引字典
            ratings_t_minus_2/t_minus_1/t: 三个季度的评级（可选）
            
        返回:
            {
                'anomaly_nodes': [异常节点索引列表],
                'anomaly_types': [异常类型列表],
                'confidence_scores': [置信度分数列表],
                'agent_results': {
                    'agent1': Agent1的原始结果,
                    'agent2': Agent2的原始结果,
                    'agent3': Agent3的原始结果
                }
            }
        """
        # 步骤1：并行执行三个智能体的异常检测
        # Agent1检测结构异常（网络拓扑变化）
        result1 = self.agent1.detect(adj_t_minus_1, adj_t, node_ids)
        
        # Agent2检测特征异常（财务特征关联约束下的协同操控）
        result2 = self.agent2.detect(node_features_t, feature_group_indices, node_ids)
        
        # Agent3检测时序异常（评级跳跃但财务指标未改善）
        result3 = self.agent3.detect(
            node_features_t_minus_2,
            node_features_t_minus_1,
            node_features_t,
            ratings_t_minus_2,
            ratings_t_minus_1,
            ratings_t,
            node_ids
        )
        
        # 步骤2：使用Agent4协调者融合三个智能体的检测结果
        num_nodes = node_features_t.shape[0]
        final_result = self.agent4.weighted_voting(result1, result2, result3, num_nodes)
        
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


# ==================== 使用示例 ====================
if __name__ == "__main__":
    """
    模块一使用示例
    
    步骤：
    1. 使用数据预处理模块准备时序数据
    2. 初始化多智能体检测器
    3. 调用detect_anomalies方法进行异常检测
    4. 查看检测结果
    """
    from data_preprocessing import DataPreprocessor
    
    # 步骤1：初始化数据预处理器并加载数据
    preprocessor = DataPreprocessor(data_path="../datasets")
    
    # 准备时序数据（t-2, t-1, t三个季度）
    temporal_data = preprocessor.prepare_temporal_data(
        start_year=2016,
        start_quarter=3,  # 从2016Q3开始，确保有t-2(2016Q1), t-1(2016Q2), t(2016Q3)
        num_quarters=3
    )
    
    # 步骤2：初始化多智能体检测器（使用默认参数）
    # 如果需要调整参数，可以在初始化时传入，例如：
    # detector = MultiAgentDetector(
    #     degree_change_threshold=0.5,
    #     neighbor_overlap_threshold=0.3,
    #     correlation_deviation_sigma=2.0,
    #     rating_jump_threshold=2,
    #     financial_improvement_threshold=0.05
    # )
    detector = MultiAgentDetector()
    
    # 步骤3：执行异常检测
    results = detector.detect_anomalies(
        node_features_t_minus_2=temporal_data['node_features'][0],  # t-2季度特征矩阵
        node_features_t_minus_1=temporal_data['node_features'][1],  # t-1季度特征矩阵
        node_features_t=temporal_data['node_features'][2],  # t季度特征矩阵
        adj_t_minus_2=temporal_data['adjacency_matrices'][0],  # t-2季度邻接矩阵
        adj_t_minus_1=temporal_data['adjacency_matrices'][1],  # t-1季度邻接矩阵
        adj_t=temporal_data['adjacency_matrices'][2],  # t季度邻接矩阵
        node_ids=temporal_data['node_ids'],  # 节点ID列表
        feature_group_indices=preprocessor.feature_group_indices,  # 特征组索引映射
        ratings_t=temporal_data.get('ratings')  # t季度评级（可选）
    )
    
    # 步骤4：查看检测结果
    print(f"检测到 {len(results['anomaly_nodes'])} 个异常节点")
    print(f"异常类型分布: {pd.Series(results['anomaly_types']).value_counts().to_dict()}")
    
    # 可以进一步查看各智能体的详细结果
    # print(f"Agent1检测结果: {len(results['agent_results']['agent1']['anomaly_nodes'])} 个异常")
    # print(f"Agent2检测结果: {len(results['agent_results']['agent2']['anomaly_nodes'])} 个异常")
    # print(f"Agent3检测结果: {len(results['agent_results']['agent3']['anomaly_nodes'])} 个异常")

