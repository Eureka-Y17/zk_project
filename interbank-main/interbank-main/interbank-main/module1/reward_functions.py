"""
奖励函数计算模块

实现5个维度的奖励函数：
1. R_systemic（系统性风险传播奖励）
2. R_topology（网络拓扑稳定性奖励）
3. R_constraint（特征关联约束一致性奖励）
4. R_early_warning（早期预警能力奖励）
5. R_consensus（多智能体协同一致性奖励）
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import defaultdict


class RewardFunctionCalculator:
    """
    奖励函数计算器
    
    基于领域知识设定奖励数值：
    - 基准值：误报惩罚 = -5
    - 比例关系：漏报惩罚 = 3×误报，正确识别 = 2×误报
    """
    
    def __init__(self,
                 reward_weights: Optional[Dict[str, float]] = None):
        """
        初始化奖励函数计算器
        
        参数:
            reward_weights: 各维度奖励的权重，默认使用领域知识设定的权重
        """
        # 默认权重（基于领域知识）
        if reward_weights is None:
            self.reward_weights = {
                'systemic': 10.0,      # 系统性风险最重要
                'topology': 8.0,       # 拓扑稳定性次重要
                'constraint': 6.0,     # 特征约束一致性
                'early_warning': 1.0,  # 早期预警
                'consensus': 1.0,      # 协同一致性
                'false_positive': 5.0, # 误报惩罚
                'miss': 15.0           # 漏报惩罚（最严重）
            }
        else:
            self.reward_weights = reward_weights
    
    def compute_systemic_reward(self,
                                detected_nodes: List[int],
                                network_centrality: np.ndarray,
                                connection_strength: np.ndarray,
                                ground_truth_anomalies: Optional[List[int]] = None) -> float:
        """
        计算系统性风险传播奖励
        
        奖励数值（基于领域知识）：
        - 检测到高中心性节点（核心银行）：+15~+30
        - 检测到中等中心性节点：+5~+15
        - 检测到低中心性节点（边缘银行）：+1~+5
        - 未检测到高中心性异常节点：-20
        
        参数:
            detected_nodes: 检测到的异常节点列表
            network_centrality: 节点中心性分数（归一化到0-1）
            connection_strength: 节点连接强度（归一化到0-1）
            ground_truth_anomalies: 真实异常节点列表（可选，用于计算漏报惩罚）
        
        返回:
            系统性风险奖励分数
        """
        reward = 0.0
        
        # 计算每个检测到的节点的系统性风险分数
        for node_idx in detected_nodes:
            if node_idx >= len(network_centrality) or node_idx >= len(connection_strength):
                continue
            
            # 系统性风险分数 = 中心性 × 连接强度（归一化到0-1）
            risk_score = network_centrality[node_idx] * connection_strength[node_idx]
            
            # 奖励 = 风险分数 × 放大系数（最大奖励30）
            node_reward = risk_score * 30.0
            reward += node_reward
        
        # 计算漏报惩罚（如果有真实标签）
        if ground_truth_anomalies is not None:
            missed_nodes = set(ground_truth_anomalies) - set(detected_nodes)
            for node_idx in missed_nodes:
                if node_idx >= len(network_centrality) or node_idx >= len(connection_strength):
                    continue
                
                # 漏检高中心性节点的惩罚更严重
                risk_score = network_centrality[node_idx] * connection_strength[node_idx]
                if risk_score > 0.5:  # 高中心性节点
                    reward -= 20.0  # 严重惩罚
                elif risk_score > 0.2:  # 中等中心性节点
                    reward -= 10.0
                else:  # 低中心性节点
                    reward -= 5.0
        
        return reward * (self.reward_weights['systemic'] / 10.0)
    
    def compute_topology_reward(self,
                                detected_nodes: List[int],
                                degree_changes: Dict[int, float],
                                neighbor_overlaps: Dict[int, float],
                                node_positions: Optional[Dict[int, str]] = None,
                                ground_truth_anomalies: Optional[List[int]] = None) -> float:
        """
        计算网络拓扑稳定性奖励
        
        奖励数值（基于领域知识）：
        - 检测到核心节点的拓扑异常：+12~+20
        - 检测到边缘节点的拓扑异常：+6~+12
        - 漏检核心节点的拓扑异常：-15
        
        参数:
            detected_nodes: 检测到的异常节点列表
            degree_changes: 节点度数变化率字典 {node_idx: change_rate}
            neighbor_overlaps: 节点邻居重叠度字典 {node_idx: overlap}
            node_positions: 节点位置字典 {node_idx: 'core'或'peripheral'}，可选
            ground_truth_anomalies: 真实异常节点列表（可选）
        
        返回:
            拓扑稳定性奖励分数
        """
        reward = 0.0
        
        for node_idx in detected_nodes:
            if node_idx not in degree_changes or node_idx not in neighbor_overlaps:
                continue
            
            # 位置权重：核心节点权重更高
            if node_positions and node_positions.get(node_idx) == 'core':
                position_weight = 2.0
            else:
                position_weight = 1.0
            
            # 拓扑异常分数 = 度数变化 × (1 - 邻居重叠度) × 位置权重
            degree_change = degree_changes[node_idx]
            neighbor_overlap = neighbor_overlaps[node_idx]
            anomaly_score = degree_change * (1.0 - neighbor_overlap) * position_weight
            
            # 奖励 = 异常分数 × 放大系数（最大奖励约20）
            node_reward = anomaly_score * 8.0
            reward += node_reward
        
        # 计算漏报惩罚
        if ground_truth_anomalies is not None:
            missed_nodes = set(ground_truth_anomalies) - set(detected_nodes)
            for node_idx in missed_nodes:
                if node_positions and node_positions.get(node_idx) == 'core':
                    reward -= 15.0  # 漏检核心节点严重惩罚
                else:
                    reward -= 8.0
        
        return reward * (self.reward_weights['topology'] / 8.0)
    
    def compute_constraint_reward(self,
                                  detected_nodes: List[int],
                                  correlation_deviations: Dict[str, Dict[int, float]],
                                  financial_rules: Optional[Dict[int, float]] = None,
                                  ground_truth_anomalies: Optional[List[int]] = None) -> float:
        """
        计算特征关联约束一致性奖励
        
        奖励数值（基于领域知识）：
        - 检测到严重违反特征关联约束的节点：+10~+18
        - 检测到轻微违反的节点：+3~+10
        - 漏检严重违反的节点：-12
        
        参数:
            detected_nodes: 检测到的异常节点列表
            correlation_deviations: 特征组相关系数偏离字典 {group_name: {node_idx: deviation}}
            financial_rules: 金融规则违反程度字典 {node_idx: violation_score}，可选
            ground_truth_anomalies: 真实异常节点列表（可选）
        
        返回:
            特征约束一致性奖励分数
        """
        reward = 0.0
        
        for node_idx in detected_nodes:
            # 找到该节点在所有特征组中的最大偏离
            max_deviation = 0.0
            for group_name, node_deviations in correlation_deviations.items():
                if node_idx in node_deviations:
                    max_deviation = max(max_deviation, abs(node_deviations[node_idx]))
            
            # 金融规则违反程度（如果有）
            rule_violation = financial_rules.get(node_idx, 1.0) if financial_rules else 1.0
            
            # 约束违反分数 = 相关系数偏离 × 金融规则违反程度
            violation_score = max_deviation * rule_violation
            
            # 奖励 = 违反分数 × 放大系数（最大奖励约18）
            node_reward = violation_score * 6.0
            reward += node_reward
        
        # 计算漏报惩罚
        if ground_truth_anomalies is not None:
            missed_nodes = set(ground_truth_anomalies) - set(detected_nodes)
            for node_idx in missed_nodes:
                # 检查是否严重违反约束
                max_deviation = 0.0
                for group_name, node_deviations in correlation_deviations.items():
                    if node_idx in node_deviations:
                        max_deviation = max(max_deviation, abs(node_deviations[node_idx]))
                
                if max_deviation > 2.0:  # 严重违反
                    reward -= 12.0
                else:
                    reward -= 6.0
        
        return reward * (self.reward_weights['constraint'] / 6.0)
    
    def compute_early_warning_reward(self,
                                     detected_nodes: List[int],
                                     detection_quarters: Dict[int, int],
                                     anomaly_occurrence_quarters: Dict[int, int]) -> float:
        """
        计算早期预警能力奖励
        
        奖励数值（基于领域知识）：
        - 提前2个季度检测：+15
        - 提前1个季度检测：+10
        - 当期检测：+5
        - 滞后检测：-5
        
        参数:
            detected_nodes: 检测到的异常节点列表
            detection_quarters: 每个节点的检测季度 {node_idx: quarter}
            anomaly_occurrence_quarters: 每个节点异常实际发生的季度 {node_idx: quarter}
        
        返回:
            早期预警奖励分数
        """
        reward = 0.0
        
        for node_idx in detected_nodes:
            if node_idx not in detection_quarters or node_idx not in anomaly_occurrence_quarters:
                continue
            
            detection_q = detection_quarters[node_idx]
            occurrence_q = anomaly_occurrence_quarters[node_idx]
            quarters_ahead = occurrence_q - detection_q
            
            # 奖励 = 基础奖励 × (提前季度数 + 1)
            base_reward = 5.0
            if quarters_ahead >= 2:
                reward += 15.0  # 提前2个季度
            elif quarters_ahead >= 1:
                reward += 10.0  # 提前1个季度
            elif quarters_ahead == 0:
                reward += 5.0   # 当期检测
            else:
                reward -= 5.0   # 滞后检测
        
        return reward * self.reward_weights['early_warning']
    
    def compute_consensus_reward(self,
                                 detected_by_agents: Dict[int, List[str]],
                                 anomaly_types_by_agents: Dict[int, Dict[str, str]]) -> float:
        """
        计算多智能体协同一致性奖励
        
        奖励数值（基于领域知识）：
        - 3个Agent都检测到：+12
        - 2个Agent检测到（不同类型）：+8
        - 2个Agent检测到（相同类型）：+5
        - 1个Agent检测到：+2
        
        参数:
            detected_by_agents: 每个节点被哪些Agent检测到 {node_idx: [agent1, agent2, agent3]}
            anomaly_types_by_agents: 每个Agent检测到的异常类型 {node_idx: {agent1: type1, agent2: type2}}
        
        返回:
            协同一致性奖励分数
        """
        reward = 0.0
        
        for node_idx, agents in detected_by_agents.items():
            num_agents = len(agents)
            
            # 获取各Agent检测到的异常类型
            types = []
            for agent in agents:
                if node_idx in anomaly_types_by_agents and agent in anomaly_types_by_agents[node_idx]:
                    types.append(anomaly_types_by_agents[node_idx][agent])
            
            unique_types = len(set(types)) if types else 0
            
            # 根据Agent数量和类型多样性计算奖励
            if num_agents == 3:
                reward += 12.0  # 三个Agent都检测到
            elif num_agents == 2:
                if unique_types == 2:
                    reward += 8.0   # 两个Agent检测到不同类型（协同效果好）
                else:
                    reward += 5.0   # 两个Agent检测到相同类型
            else:
                reward += 2.0   # 只有一个Agent检测到
        
        return reward * self.reward_weights['consensus']
    
    def compute_false_positive_penalty(self,
                                        detected_nodes: List[int],
                                        ground_truth_anomalies: List[int],
                                        is_weak_label: bool = True) -> float:
        """
        计算误报惩罚
        
        惩罚数值（基于领域知识）：
        - 强标签：误报一个节点：-5
        - 弱标签：误报一个节点：-2（更宽松，因为弱标签可能不准确）
        
        参数:
            detected_nodes: 检测到的异常节点列表
            ground_truth_anomalies: 真实异常节点列表
            is_weak_label: 是否为弱标签（默认True，因为使用评级下调作为弱标签）
        
        返回:
            误报惩罚分数（负数）
        """
        false_positives = set(detected_nodes) - set(ground_truth_anomalies)
        
        # 弱标签使用更宽松的惩罚
        if is_weak_label:
            penalty_per_node = -2.0  # 弱标签：每个误报-2（更宽松）
        else:
            penalty_per_node = -5.0  # 强标签：每个误报-5
        
        penalty = len(false_positives) * penalty_per_node
        return penalty * self.reward_weights['false_positive']
    
    def compute_total_reward(self,
                             detected_nodes: List[int],
                             agent_results: Dict[str, Dict],
                             network_data: Dict,
                             ground_truth: Optional[Dict] = None) -> Dict[str, float]:
        """
        计算总奖励
        
        参数:
            detected_nodes: 检测到的异常节点列表
            agent_results: 各Agent的检测结果
            network_data: 网络数据（中心性、连接强度、度数变化等）
            ground_truth: 真实标签（可选）
        
        返回:
            各维度奖励和总奖励的字典
        """
        rewards = {}
        
        # 提取ground truth（如果有）
        ground_truth_anomalies = ground_truth.get('anomaly_nodes', []) if ground_truth else None
        detection_quarters = ground_truth.get('detection_quarters', {}) if ground_truth else {}
        occurrence_quarters = ground_truth.get('occurrence_quarters', {}) if ground_truth else {}
        
        # 1. 系统性风险奖励
        rewards['systemic'] = self.compute_systemic_reward(
            detected_nodes,
            network_data.get('centrality', np.zeros(len(detected_nodes))),
            network_data.get('connection_strength', np.zeros(len(detected_nodes))),
            ground_truth_anomalies
        )
        
        # 2. 拓扑稳定性奖励
        rewards['topology'] = self.compute_topology_reward(
            detected_nodes,
            network_data.get('degree_changes', {}),
            network_data.get('neighbor_overlaps', {}),
            network_data.get('node_positions'),
            ground_truth_anomalies
        )
        
        # 3. 特征约束一致性奖励
        rewards['constraint'] = self.compute_constraint_reward(
            detected_nodes,
            network_data.get('correlation_deviations', {}),
            network_data.get('financial_rules'),
            ground_truth_anomalies
        )
        
        # 4. 早期预警奖励（如果有季度信息）
        if detection_quarters and occurrence_quarters:
            rewards['early_warning'] = self.compute_early_warning_reward(
                detected_nodes,
                detection_quarters,
                occurrence_quarters
            )
        else:
            rewards['early_warning'] = 0.0
        
        # 5. 协同一致性奖励（只对融合后的节点计算）
        detected_by_agents = defaultdict(list)
        anomaly_types_by_agents = defaultdict(dict)
        
        # 只考虑融合后的节点（detected_nodes），而不是所有Agent检测到的节点
        detected_nodes_set = set(detected_nodes)
        
        for agent_name, result in agent_results.items():
            agent_nodes = result.get('anomaly_nodes', [])
            agent_types = result.get('anomaly_types', [])
            for i, node_idx in enumerate(agent_nodes):
                # 只对融合后的节点计算协同奖励
                if node_idx in detected_nodes_set:
                    detected_by_agents[node_idx].append(agent_name)
                    if i < len(agent_types):
                        if node_idx not in anomaly_types_by_agents:
                            anomaly_types_by_agents[node_idx] = {}
                        anomaly_types_by_agents[node_idx][agent_name] = agent_types[i]
        
        rewards['consensus'] = self.compute_consensus_reward(
            dict(detected_by_agents),
            dict(anomaly_types_by_agents)
        )
        
        # 6. 误报惩罚（如果有真实标签）
        # 判断是否为弱标签（如果描述中包含"Rating-based"，则是弱标签）
        is_weak_label = False
        if ground_truth:
            description = ground_truth.get('description', '').lower()
            is_weak_label = 'rating' in description or 'weak' in description
        
        if ground_truth_anomalies is not None:
            rewards['false_positive'] = self.compute_false_positive_penalty(
                detected_nodes,
                ground_truth_anomalies,
                is_weak_label=is_weak_label
            )
        else:
            rewards['false_positive'] = 0.0
        
        # 7. 计算总奖励
        rewards['total'] = (
            rewards['systemic'] +
            rewards['topology'] +
            rewards['constraint'] +
            rewards['early_warning'] +
            rewards['consensus'] +
            rewards['false_positive']
        )
        
        return rewards
