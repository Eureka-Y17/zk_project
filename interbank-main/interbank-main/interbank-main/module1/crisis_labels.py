"""
历史危机事件标签加载模块

根据README.md，数据集包含以下历史危机事件：
- 2023年Q1：硅谷银行（SVB）、签名银行、第一共和银行、瑞信集团
- 2020年Q1：COVID-19疫情冲击
- 2018年Q4：土耳其里拉危机相关银行

本模块用于加载这些危机事件作为真实标签（ground truth）
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Set
import os


class CrisisLabelLoader:
    """
    历史危机事件标签加载器
    """
    
    def __init__(self, data_path: Optional[str] = None):
        """
        初始化危机标签加载器
        
        参数:
            data_path: 数据路径，默认使用相对路径
        """
        if data_path is None:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            self.data_path = os.path.normpath(os.path.join(current_dir, "..", "datasets"))
        else:
            self.data_path = data_path
        
        # 定义历史危机事件（基于README.md和领域知识）
        self.crisis_events = {
            # 2023年Q1：硅谷银行危机
            (2023, 1): {
                'description': 'SVB Crisis (Silicon Valley Bank, Signature Bank, First Republic Bank, Credit Suisse)',
                'keywords': ['silicon', 'valley', 'svb', 'signature', 'first republic', 'credit suisse', 'cs'],
                'related_quarters': [(2022, 4), (2022, 3)],  # 可能在前几个季度就有异常
            },
            # 2020年Q1：COVID-19疫情冲击
            (2020, 1): {
                'description': 'COVID-19 Pandemic Impact',
                'keywords': ['covid', 'pandemic', 'coronavirus'],
                'related_quarters': [(2019, 4), (2019, 3)],
            },
            # 2018年Q4：土耳其里拉危机
            (2018, 4): {
                'description': 'Turkish Lira Crisis',
                'keywords': ['turkish', 'lira', 'turkey', 'turkiye'],
                'related_quarters': [(2018, 3), (2018, 2)],
            },
        }
    
    def load_crisis_labels(self,
                          year: int,
                          quarter: int,
                          node_ids: List[int],
                          node_names: Optional[List[str]] = None) -> Dict:
        """
        加载指定季度的危机标签
        
        参数:
            year: 年份
            quarter: 季度（1-4）
            node_ids: 节点ID列表
            node_names: 节点名称列表（可选，用于关键词匹配）
        
        返回:
            包含异常节点列表和季度信息的字典
        """
        anomaly_nodes = []
        detection_quarters = {}
        occurrence_quarters = {}
        
        # 检查是否是危机季度
        if (year, quarter) in self.crisis_events:
            crisis_info = self.crisis_events[(year, quarter)]
            
            # 方法1：通过关键词匹配节点名称
            if node_names:
                for i, node_name in enumerate(node_names):
                    node_name_lower = str(node_name).lower()
                    for keyword in crisis_info['keywords']:
                        if keyword.lower() in node_name_lower:
                            if i < len(node_ids):
                                anomaly_nodes.append(node_ids[i])
                                detection_quarters[node_ids[i]] = quarter
                                occurrence_quarters[node_ids[i]] = quarter
                            break
            
            # 方法2：通过评级变化识别（如果评级大幅下降，可能是异常）
            # 这个方法需要加载评级数据
            try:
                node_file = os.path.join(self.data_path, "nodes", f"{year}Q{quarter}.csv")
                if os.path.exists(node_file):
                    df = pd.read_csv(node_file)
                    
                    # 检查是否有评级列
                    if 'rank_next_quarter' in df.columns:
                        # 如果评级是D（最低），可能是异常
                        # 或者评级大幅下降（需要与前一个季度比较）
                        for idx, row in df.iterrows():
                            if idx < len(node_ids):
                                node_id = node_ids[idx]
                                rating = row.get('rank_next_quarter', np.nan)
                                
                                # 如果评级是D（假设D=4是最低评级）
                                if not np.isnan(rating) and rating >= 3.5:  # D级或接近D级
                                    if node_id not in anomaly_nodes:
                                        anomaly_nodes.append(node_id)
                                        detection_quarters[node_id] = quarter
                                        occurrence_quarters[node_id] = quarter
            except Exception as e:
                print(f"警告：加载评级数据失败: {e}")
        
        # 检查相关季度（可能在前几个季度就有异常）
        for (crisis_year, crisis_quarter), crisis_info in self.crisis_events.items():
            if (year, quarter) in crisis_info.get('related_quarters', []):
                # 这是危机前的季度，可能也有异常
                if node_names:
                    for i, node_name in enumerate(node_names):
                        node_name_lower = str(node_name).lower()
                        for keyword in crisis_info['keywords']:
                            if keyword.lower() in node_name_lower:
                                if i < len(node_ids):
                                    if node_ids[i] not in anomaly_nodes:
                                        anomaly_nodes.append(node_ids[i])
                                        detection_quarters[node_ids[i]] = quarter
                                        occurrence_quarters[node_ids[i]] = crisis_quarter  # 异常实际发生在危机季度
                                break
        
        return {
            'anomaly_nodes': anomaly_nodes,
            'detection_quarters': detection_quarters,
            'occurrence_quarters': occurrence_quarters,
            'description': self.crisis_events.get((year, quarter), {}).get('description', '')
        }
    
    def load_rating_based_labels(self,
                                 year: int,
                                 quarter: int,
                                 node_ids: List[int],
                                 rating_drop_threshold: float = 0.5,
                                 rating_low_threshold: float = 3.0,
                                 lookback_quarters: int = 2) -> Dict:
        """
        基于评级下调的弱标签（优化版：更宽松的检测）
        
        策略：
        1. 如果银行在t季度评级下调（下降>=0.5个等级），则t-1或t-2季度可能异常
        2. 如果银行当前评级很低（>=3.0，即C级或D级），标记为异常
        3. 检查前lookback_quarters个季度，找到评级下降的节点
        
        参数:
            year: 年份
            quarter: 季度
            node_ids: 节点ID列表
            rating_drop_threshold: 评级下降阈值（默认0.5，即下降0.5个等级就标记）
            rating_low_threshold: 低评级阈值（默认3.0，即C级或D级）
            lookback_quarters: 向前查看的季度数（默认2，即查看t-1和t-2季度）
        
        返回:
            包含异常节点列表的字典
        """
        anomaly_nodes = []
        detection_quarters = {}
        occurrence_quarters = {}
        
        try:
            # 加载当前季度和前面几个季度的评级数据
            current_file = os.path.join(self.data_path, "nodes", f"{year}Q{quarter}.csv")
            
            if not os.path.exists(current_file):
                return {
                    'anomaly_nodes': [],
                    'detection_quarters': {},
                    'occurrence_quarters': {},
                    'description': 'Rating-based weak labels (file not found)'
                }
            
            df_current = pd.read_csv(current_file)
            
            # 如果当前季度没有评级列，尝试从历史季度获取评级数据
            current_has_rating = 'rank_next_quarter' in df_current.columns
            if not current_has_rating:
                # 尝试从历史季度加载评级数据（用于评级下降检测）
                # 即使当前季度没有评级列，我们仍然可以通过历史季度检测评级下降
                pass  # 继续执行，尝试从历史数据获取评级
            
            # 加载前面几个季度的数据
            historical_data = {}
            for q_offset in range(1, lookback_quarters + 1):
                target_quarter = quarter - q_offset
                target_year = year
                while target_quarter < 1:
                    target_quarter += 4
                    target_year -= 1
                
                hist_file = os.path.join(self.data_path, "nodes", f"{target_year}Q{target_quarter}.csv")
                if os.path.exists(hist_file):
                    try:
                        df_hist = pd.read_csv(hist_file)
                        if 'rank_next_quarter' in df_hist.columns:
                            historical_data[q_offset] = {
                                'df': df_hist,
                                'year': target_year,
                                'quarter': target_quarter
                            }
                    except:
                        continue
            
            # 检查每个节点
            for idx, row_current in df_current.iterrows():
                if idx >= len(node_ids):
                    continue
                
                node_id = node_ids[idx]
                current_rating = row_current.get('rank_next_quarter', np.nan)
                
                # 如果当前季度没有评级数据，尝试从历史季度获取
                if np.isnan(current_rating) and len(historical_data) > 0:
                    # 尝试从最近的季度获取评级
                    for q_offset in sorted(historical_data.keys()):
                        hist_info = historical_data[q_offset]
                        df_hist = hist_info['df']
                        if idx < len(df_hist):
                            hist_rating = df_hist.iloc[idx].get('rank_next_quarter', np.nan)
                            if not np.isnan(hist_rating):
                                current_rating = hist_rating  # 使用历史评级作为当前评级
                                break
                
                if np.isnan(current_rating):
                    continue
                
                # 策略1：如果当前评级很低（D级），标记为异常
                # 修复：只标记真正低评级的节点（D级），而不是C级
                if current_rating >= rating_low_threshold:
                    if node_id not in anomaly_nodes:
                        anomaly_nodes.append(node_id)
                        # 异常可能在前1-2个季度就开始了
                        detection_quarters[node_id] = quarter - 1 if quarter > 1 else 4
                        occurrence_quarters[node_id] = quarter
                    continue
                
                # 策略2：检查评级下降（与前面几个季度比较）
                for q_offset, hist_info in historical_data.items():
                    df_hist = hist_info['df']
                    if idx < len(df_hist):
                        hist_rating = df_hist.iloc[idx].get('rank_next_quarter', np.nan)
                        
                        if not np.isnan(hist_rating):
                            rating_drop = current_rating - hist_rating
                            
                            # 如果评级下降超过阈值，标记为异常
                            if rating_drop >= rating_drop_threshold:
                                if node_id not in anomaly_nodes:
                                    anomaly_nodes.append(node_id)
                                    # 异常在历史季度检测，在当前季度发生
                                    detection_quarters[node_id] = hist_info['quarter']
                                    occurrence_quarters[node_id] = quarter
                                break  # 找到一个下降就足够了
                
        except Exception as e:
            print(f"警告：加载评级数据失败: {e}")
        
        # 生成描述信息
        if current_has_rating:
            desc = f'Rating-based weak labels ({len(anomaly_nodes)} anomalies)'
        else:
            # 当前季度没有评级列，但可能从历史季度检测到评级下降
            if len(historical_data) > 0:
                desc = f'Rating-based weak labels (from historical quarters, {len(anomaly_nodes)} anomalies)'
            else:
                desc = f'Rating-based weak labels (no rating data available, {len(anomaly_nodes)} anomalies)'
        
        return {
            'anomaly_nodes': anomaly_nodes,
            'detection_quarters': detection_quarters,
            'occurrence_quarters': occurrence_quarters,
            'description': desc
        }
    
    def get_ground_truth_strict_anomaly(self,
                                       year: int,
                                       quarter: int,
                                       node_ids: List[int],
                                       downgrade_threshold: float = 2.0,
                                       min_centrality_percentile: float = 50.0,
                                       use_d_rating: bool = True,
                                       use_centrality_filter: bool = True) -> Dict:
        """
        严格异常标签（更符合异常检测定义）
        
        策略：
        1. D级节点（评级=4）：最严重的异常
        2. 大幅降级（下降>=2个等级）且降到D级（不包括C级）
        3. 结合网络中心性：优先考虑高中心性节点（前50%）
        4. 结合历史危机事件：已知的危机节点
        
        参数:
            year: 年份
            quarter: 季度
            node_ids: 节点ID列表
            downgrade_threshold: 评级下降阈值（默认2.0，即下降2个等级）
            min_centrality_percentile: 最小中心性百分位数（默认50，即前50%）
            use_d_rating: 是否使用D级节点（默认True）
            use_centrality_filter: 是否使用中心性过滤（默认True）
        
        返回:
            真实标签字典
        """
        anomaly_nodes = []
        detection_quarters = {}
        occurrence_quarters = {}
        
        # 1. D级节点（最严重的异常）
        if use_d_rating:
            d_rating_labels = self.get_ground_truth_d_rating(year, quarter, node_ids)
            anomaly_nodes.extend(d_rating_labels['anomaly_nodes'])
            detection_quarters.update(d_rating_labels['detection_quarters'])
            occurrence_quarters.update(d_rating_labels['occurrence_quarters'])
        
        # 2. 大幅降级且降到D级（不包括C级）
        current_file = os.path.join(self.data_path, "nodes", f"{year}Q{quarter}.csv")
        prev_quarter = quarter - 1
        prev_year = year
        if prev_quarter < 1:
            prev_quarter = 4
            prev_year = year - 1
        prev_file = os.path.join(self.data_path, "nodes", f"{prev_year}Q{prev_quarter}.csv")
        
        try:
            if os.path.exists(current_file) and os.path.exists(prev_file):
                df_current = pd.read_csv(current_file)
                df_prev = pd.read_csv(prev_file)
                
                if 'rank_next_quarter' in df_current.columns and 'rank_next_quarter' in df_prev.columns:
                    for idx, row_current in df_current.iterrows():
                        if idx < len(node_ids) and idx < len(df_prev):
                            current_quarter_rating = df_prev.iloc[idx].get('rank_next_quarter', np.nan)
                            next_quarter_rating = row_current.get('rank_next_quarter', np.nan)
                            
                            if not np.isnan(current_quarter_rating) and not np.isnan(next_quarter_rating):
                                rating_drop = next_quarter_rating - current_quarter_rating
                                
                                # 只保留大幅降级（>=2个等级）且降到D级（评级=4）的节点
                                if rating_drop >= downgrade_threshold and next_quarter_rating == 4.0:
                                    node_id = node_ids[idx]
                                    if node_id not in anomaly_nodes:
                                        anomaly_nodes.append(node_id)
                                        detection_quarters[node_id] = quarter
                                        occurrence_quarters[node_id] = quarter + 1 if quarter < 4 else 1
        except Exception as e:
            print(f"警告：加载降级数据失败: {e}")
        
        # 3. 结合网络中心性过滤（可选）
        if use_centrality_filter and len(anomaly_nodes) > 0:
            try:
                # 加载边数据计算中心性
                edge_file = os.path.join(self.data_path, "edges", f"edge_{year}Q{quarter}.csv")
                if os.path.exists(edge_file):
                    edge_df = pd.read_csv(edge_file)
                    
                    # 计算节点度数（简化版中心性）
                    degrees = {}
                    for _, row in edge_df.iterrows():
                        source_id = int(row['Sourceid'])
                        target_id = int(row['Targetid'])
                        degrees[source_id] = degrees.get(source_id, 0) + 1
                        degrees[target_id] = degrees.get(target_id, 0) + 1
                    
                    # 获取所有节点的度数
                    node_degrees = [degrees.get(node_id, 0) for node_id in node_ids]
                    
                    if len(node_degrees) > 0 and max(node_degrees) > 0:
                        # 计算中心性阈值
                        centrality_threshold = np.percentile(node_degrees, min_centrality_percentile)
                        
                        # 过滤：只保留高中心性节点
                        filtered_anomaly_nodes = []
                        filtered_detection_quarters = {}
                        filtered_occurrence_quarters = {}
                        
                        for node_id in anomaly_nodes:
                            node_idx = node_ids.index(node_id) if node_id in node_ids else -1
                            if node_idx >= 0 and node_degrees[node_idx] >= centrality_threshold:
                                filtered_anomaly_nodes.append(node_id)
                                if node_id in detection_quarters:
                                    filtered_detection_quarters[node_id] = detection_quarters[node_id]
                                if node_id in occurrence_quarters:
                                    filtered_occurrence_quarters[node_id] = occurrence_quarters[node_id]
                        
                        anomaly_nodes = filtered_anomaly_nodes
                        detection_quarters = filtered_detection_quarters
                        occurrence_quarters = filtered_occurrence_quarters
            except Exception as e:
                print(f"警告：中心性过滤失败: {e}")
        
        # 4. 结合历史危机事件
        crisis_labels = self.load_crisis_labels(year, quarter, node_ids, None)
        all_anomaly_nodes = list(set(anomaly_nodes + crisis_labels['anomaly_nodes']))
        detection_quarters.update(crisis_labels['detection_quarters'])
        occurrence_quarters.update(crisis_labels['occurrence_quarters'])
        
        return {
            'anomaly_nodes': all_anomaly_nodes,
            'detection_quarters': detection_quarters,
            'occurrence_quarters': occurrence_quarters,
            'description': f'Strict anomaly labels ({len(all_anomaly_nodes)} anomalies, D-rating: {len([n for n in anomaly_nodes if n not in crisis_labels["anomaly_nodes"]])}, Crisis: {len(crisis_labels["anomaly_nodes"])})'
        }
    
    def get_ground_truth_rating_downgrade(self,
                                          year: int,
                                          quarter: int,
                                          node_ids: List[int],
                                          downgrade_threshold: float = 1.0,
                                          low_rating_threshold: float = 3.0) -> Dict:
        """
        使用"下一季度降级"作为异常标签（推荐方法）
        
        原理：
        - 如果节点在下一季度评级下降，说明当前季度可能已经存在异常
        - 更符合异常检测的定义：提前预警，而不是等到降级后才检测
        - 与其他模型一致：其他模型也使用下一季度的评级作为标签
        
        重要说明：
        - `rank_next_quarter`列表示下一季度的评级
        - 例如：2022Q1的`rank_next_quarter`列 = 2022Q2的评级
        - 所以只需要读取当前季度的数据文件，`rank_next_quarter`列就是下一季度的评级
        
        策略：
        1. 如果节点在下一季度评级下降>=阈值个等级，标记为异常
        2. 如果节点在下一季度降到C级（3）或D级（4），标记为异常
        
        参数:
            year: 年份
            quarter: 季度
            node_ids: 节点ID列表
            downgrade_threshold: 评级下降阈值（默认1.0，即下降1个等级）
            low_rating_threshold: 低评级阈值（默认3.0，即C级或D级）
        
        返回:
            真实标签字典
        """
        anomaly_nodes = []
        detection_quarters = {}
        occurrence_quarters = {}
        
        # 加载当前季度和前一季度的数据文件
        # 注意：rank_next_quarter列表示下一季度的评级
        # 所以需要比较：当前季度的rank_next_quarter（下一季度评级）vs 前一季度的rank_next_quarter（当前季度评级）
        current_file = os.path.join(self.data_path, "nodes", f"{year}Q{quarter}.csv")
        prev_quarter = quarter - 1
        prev_year = year
        if prev_quarter < 1:
            prev_quarter = 4
            prev_year = year - 1
        prev_file = os.path.join(self.data_path, "nodes", f"{prev_year}Q{prev_quarter}.csv")
        
        try:
            if os.path.exists(current_file):
                df_current = pd.read_csv(current_file)
                
                # 检查是否有rank_next_quarter列（这是下一季度的评级）
                if 'rank_next_quarter' in df_current.columns:
                    # 如果有前一季度的数据，可以比较评级变化
                    if os.path.exists(prev_file):
                        df_prev = pd.read_csv(prev_file)
                        if 'rank_next_quarter' in df_prev.columns:
                            # 前一季度的rank_next_quarter = 当前季度的评级
                            # 当前季度的rank_next_quarter = 下一季度的评级
                            for idx, row_current in df_current.iterrows():
                                if idx < len(node_ids) and idx < len(df_prev):
                                    current_quarter_rating = df_prev.iloc[idx].get('rank_next_quarter', np.nan)  # 当前季度的评级
                                    next_quarter_rating = row_current.get('rank_next_quarter', np.nan)  # 下一季度的评级
                                    
                                    if not np.isnan(current_quarter_rating) and not np.isnan(next_quarter_rating):
                                        rating_drop = next_quarter_rating - current_quarter_rating
                                        
                                        # 策略1：评级下降>=阈值个等级
                                        # 策略2：降到C级（3）或D级（4）
                                        if rating_drop >= downgrade_threshold or next_quarter_rating >= low_rating_threshold:
                                            node_id = node_ids[idx]
                                            if node_id not in anomaly_nodes:
                                                anomaly_nodes.append(node_id)
                                                detection_quarters[node_id] = quarter
                                                occurrence_quarters[node_id] = quarter + 1 if quarter < 4 else 1
                        else:
                            print(f"警告：前一季度（{prev_year}Q{prev_quarter}）数据文件没有rank_next_quarter列")
                    else:
                        # 如果没有前一季度的数据，只检查下一季度是否降到C级或D级
                        print(f"警告：前一季度（{prev_year}Q{prev_quarter}）数据文件不存在，只检查低评级")
                        for idx, row_current in df_current.iterrows():
                            if idx < len(node_ids):
                                next_quarter_rating = row_current.get('rank_next_quarter', np.nan)
                                
                                if not np.isnan(next_quarter_rating) and next_quarter_rating >= low_rating_threshold:
                                    node_id = node_ids[idx]
                                    if node_id not in anomaly_nodes:
                                        anomaly_nodes.append(node_id)
                                        detection_quarters[node_id] = quarter
                                        occurrence_quarters[node_id] = quarter + 1 if quarter < 4 else 1
                else:
                    print(f"警告：当前季度（{year}Q{quarter}）数据文件没有rank_next_quarter列")
            else:
                print(f"警告：当前季度（{year}Q{quarter}）数据文件不存在")
        except Exception as e:
            print(f"警告：加载评级降级数据失败: {e}")
            import traceback
            traceback.print_exc()
        
        return {
            'anomaly_nodes': anomaly_nodes,
            'detection_quarters': detection_quarters,
            'occurrence_quarters': occurrence_quarters,
            'description': f'Rating downgrade labels ({len(anomaly_nodes)} anomalies)'
        }
    
    def get_ground_truth_d_rating(self,
                                  year: int,
                                  quarter: int,
                                  node_ids: List[int]) -> Dict:
        """
        使用D级（评级=4）作为异常标签（推荐方法）
        
        原理：
        - D级是最低评级，代表高风险
        - 其他模型也使用recall_r4（D级召回率）作为重要指标
        - 简单直接，不需要复杂的阈值设置
        
        参数:
            year: 年份
            quarter: 季度
            node_ids: 节点ID列表
        
        返回:
            真实标签字典
        """
        anomaly_nodes = []
        detection_quarters = {}
        occurrence_quarters = {}
        
        # 加载下一季度的评级数据（因为rank_next_quarter是下一季度的评级）
        # 如果当前是2022Q4，则rank_next_quarter是2023Q1的评级
        next_quarter = quarter + 1
        next_year = year
        if next_quarter > 4:
            next_quarter = 1
            next_year = year + 1
        
        try:
            node_file = os.path.join(self.data_path, "nodes", f"{next_year}Q{next_quarter}.csv")
            if os.path.exists(node_file):
                df = pd.read_csv(node_file)
                if 'rank_next_quarter' in df.columns:
                    for idx, row in df.iterrows():
                        if idx < len(node_ids):
                            rating = row.get('rank_next_quarter', np.nan)
                            # D级（评级=4）作为异常标签
                            if not np.isnan(rating) and int(rating) == 4:
                                node_id = node_ids[idx]
                                if node_id not in anomaly_nodes:
                                    anomaly_nodes.append(node_id)
                                    detection_quarters[node_id] = quarter
                                    occurrence_quarters[node_id] = next_quarter
        except Exception as e:
            print(f"警告：加载D级评级数据失败: {e}")
        
        return {
            'anomaly_nodes': anomaly_nodes,
            'detection_quarters': detection_quarters,
            'occurrence_quarters': occurrence_quarters,
            'description': f'D-rating based labels ({len(anomaly_nodes)} anomalies)'
        }
    
    def get_ground_truth(self,
                        year: int,
                        quarter: int,
                        node_ids: List[int],
                        node_names: Optional[List[str]] = None,
                        use_rating_labels: bool = True,
                        use_strict_anomaly: bool = True,  # 新增：是否使用严格异常标签（推荐）
                        use_downgrade: bool = False,  # 改为False，默认使用严格异常标签
                        use_d_rating: bool = False,  # 改为False
                        downgrade_threshold: float = 2.0,
                        low_rating_threshold: float = 3.0,
                        min_centrality_percentile: float = 50.0,  # 新增：中心性百分位数
                        use_centrality_filter: bool = True,  # 新增：是否使用中心性过滤
                        rating_drop_threshold: float = 1.0,
                        rating_low_threshold: float = 3.5) -> Dict:
        """
        获取真实标签（结合危机事件和评级标签）
        
        参数:
            year: 年份
            quarter: 季度
            node_ids: 节点ID列表
            node_names: 节点名称列表（可选）
            use_rating_labels: 是否使用评级标签（默认True）
            use_strict_anomaly: 是否使用严格异常标签（默认True，推荐）
            use_downgrade: 是否使用降级标签（默认False）
            use_d_rating: 是否使用D级标签（默认False）
            downgrade_threshold: 评级下降阈值（默认2.0）
            low_rating_threshold: 低评级阈值（默认3.0）
            min_centrality_percentile: 最小中心性百分位数（默认50，即前50%）
            use_centrality_filter: 是否使用中心性过滤（默认True）
            rating_drop_threshold: 评级下降阈值（仅在use_strict_anomaly=False时使用）
            rating_low_threshold: 低评级阈值（仅在use_strict_anomaly=False时使用）
        
        返回:
            真实标签字典
        """
        # 加载危机事件标签
        crisis_labels = self.load_crisis_labels(year, quarter, node_ids, node_names)
        
        # 合并评级标签
        if use_rating_labels:
            if use_strict_anomaly:
                # 推荐方法：使用严格异常标签
                rating_labels = self.get_ground_truth_strict_anomaly(
                    year, quarter, node_ids,
                    downgrade_threshold=downgrade_threshold,
                    min_centrality_percentile=min_centrality_percentile,
                    use_d_rating=True,
                    use_centrality_filter=use_centrality_filter
                )
            elif use_downgrade:
                # 方法2：使用"下一季度降级"作为异常标签
                rating_labels = self.get_ground_truth_rating_downgrade(
                    year, quarter, node_ids,
                    downgrade_threshold=downgrade_threshold,
                    low_rating_threshold=low_rating_threshold
                )
            elif use_d_rating:
                # 方法3：使用D级（评级=4）作为异常标签
                rating_labels = self.get_ground_truth_d_rating(year, quarter, node_ids)
            else:
                # 方法4：使用评级下调作为异常标签（旧方法）
                rating_labels = self.load_rating_based_labels(
                    year, quarter, node_ids,
                    rating_drop_threshold=rating_drop_threshold,
                    rating_low_threshold=rating_low_threshold,
                    lookback_quarters=2
                )
            
            # 合并异常节点
            all_anomaly_nodes = list(set(crisis_labels['anomaly_nodes'] + rating_labels['anomaly_nodes']))
            
            # 合并季度信息
            detection_quarters = {**crisis_labels['detection_quarters'], **rating_labels['detection_quarters']}
            occurrence_quarters = {**crisis_labels['occurrence_quarters'], **rating_labels['occurrence_quarters']}
            
            return {
                'anomaly_nodes': all_anomaly_nodes,
                'detection_quarters': detection_quarters,
                'occurrence_quarters': occurrence_quarters,
                'description': f"{rating_labels['description']} + Crisis events ({len(crisis_labels['anomaly_nodes'])} from crisis), Total: {len(all_anomaly_nodes)}"
            }
        else:
            return crisis_labels
