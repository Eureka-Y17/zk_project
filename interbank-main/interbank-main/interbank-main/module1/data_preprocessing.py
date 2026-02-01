"""
数据预处理模块
功能：加载和预处理银行间网络数据，为模块一提供输入

主要功能：
1. 加载季度数据（节点特征和边关系）
2. 数据清洗（处理缺失值、异常值）
3. 特征归一化
4. 构建时序数据（t, t-1, t-2季度）
5. 特征分组（6大特征组）
"""

import pandas as pd
import numpy as np
import torch
from typing import Dict, Tuple, List
import os
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """
    数据预处理类
    负责加载、清洗和预处理银行间网络数据
    """
    
    # ==================== 特征分组配置 ====================
    # 根据方案终稿，定义6大特征组及其对应的特征名称
    FEATURE_GROUPS = {
        'asset_liability': [
            'Total_assets', 'Total_liabilities', 'Equity'
        ],
        'capital_adequacy': [
            'Total_Capital', 'Tier_1_Capital', 'Tier_1_Ratio', 
            'Total_capital_adequacy_ratio', 'Unadjusted_leverage_ratio'
        ],
        'loan_deposit': [
            'Customer_loans_&_advances_/_Total_assets',
            'Gross_loans_&_advances_to_customers',
            'Loans_&_advances_to_customers_/_Total_deposits_&_other_interest-bearing_liabilities',
            'Loans_&_advances_to_customers_/_Deposits_&_short-term_funding'
        ],
        'profitability': [
            'Net_income', 'Return_on_average_equity_(ROAE)', 
            'Net_interest_margin_(average_interest_earning_assets)',
            'Interest_income_/_average_interest_earning_assets'
        ],
        'liquidity': [
            'Liquid_assets', 'Liquid_assets_(including_available_for_sale_&_held_to_maturity)_/_Total_assets',
            'Deposits_and_short-term_funding'
        ],
        'risk_indicators': [
            'Impaired_loans_/_Gross_customer_loans_&_advances',
            'Loan_loss_reserves_/_Impaired_loans',
            'Net_charge_offs_(NCOs)_/_Average_gross_customer_loans_&_advances'
        ]
    }
    
    # 数据集路径配置（使用相对路径，自动计算）
    # 默认路径会在__init__中根据传入的data_path或当前文件位置自动计算
    
    def __init__(self,
                 data_path: str = None,
                 imputation_method: str = 'knn',
                 normalize_method: str = 'zscore',
                 n_neighbors: int = 5,
                 attack_rate: float = 0):
        """
        初始化数据预处理器

        参数:
            data_path: 数据根目录路径，如果为None则使用默认路径
            imputation_method: 缺失值填补方法 ('knn', 'mean', 'median')
            normalize_method: 归一化方法 ('zscore', 'minmax')
            n_neighbors: KNN填补时的邻居数量
            attack_rate: 攻击率，>0 时从 datasets/nodes{attack_rate}/、edges{attack_rate}/ 读攻击数据
        """
        # 如果没有传入 data_path，使用相对路径（相对于当前文件）
        if data_path is None:
            # 获取当前文件所在目录
            current_dir = os.path.dirname(os.path.abspath(__file__))
            # 向上找到 datasets 目录
            data_path = os.path.join(current_dir, "..", "datasets")
            data_path = os.path.normpath(data_path)  # 规范化路径

        self.data_path = data_path
        self.imputation_method = imputation_method
        self.normalize_method = normalize_method
        self.n_neighbors = n_neighbors
        self.attack_rate = attack_rate

        # 根据 data_path 和 attack_rate 生成 nodes / edges 目录（与 credit_rating_under_attack 一致）
        suffix = str(attack_rate) if attack_rate else ""
        self.NODES_DIR = os.path.join(self.data_path, "nodes" + suffix)
        self.EDGES_DIR = os.path.join(self.data_path, "edges" + suffix)
        
        # 初始化归一化器
        self.scaler = StandardScaler() if normalize_method == 'zscore' else None
        
        # 存储特征列名（在加载第一个文件后确定）
        self.feature_columns = None
        
        # 存储特征组索引映射
        self.feature_group_indices = {}
        
    def _quarter_to_filename(self, year: int, quarter: int) -> Tuple[str, str]:
        """
        将年份和季度转换为文件名
        
        参数:
            year: 年份（如2016）
            quarter: 季度（1-4）
            
        返回:
            (节点文件名, 边文件名)
        """
        quarter_str = f"{year}Q{quarter}"
        node_file = os.path.join(self.NODES_DIR, f"{quarter_str}.csv")
        edge_file = os.path.join(self.EDGES_DIR, f"edge_{quarter_str}.csv")
        return node_file, edge_file
    
    def load_single_quarter_data(self, year: int, quarter: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        加载单个季度的数据
        
        参数:
            year: 年份
            quarter: 季度（1-4）
            
        返回:
            (节点数据DataFrame, 边数据DataFrame)
            
        说明:
            - 节点数据包含70个财务特征和评级信息
            - 边数据包含Sourceid, Targetid, Weights
        """
        node_file, edge_file = self._quarter_to_filename(year, quarter)

        # 检查文件是否存在
        if not os.path.exists(node_file):
            hint = ""
            if getattr(self, "attack_rate", 0):
                hint = (
                    f" 攻击模式下请先为该季度生成攻击数据，例如："
                    f" python methods/credit_rating_under_attack/attack_methods/attack.py"
                    f" --year {year} --Q {quarter} --attack_rate {self.attack_rate}"
                )
            raise FileNotFoundError(f"节点文件不存在: {node_file}{hint}")
        if not os.path.exists(edge_file):
            hint = ""
            if getattr(self, "attack_rate", 0):
                hint = (
                    f" 攻击模式下请先为该季度生成攻击数据，例如："
                    f" python methods/credit_rating_under_attack/attack_methods/attack.py"
                    f" --year {year} --Q {quarter} --attack_rate {self.attack_rate}"
                )
            raise FileNotFoundError(f"边文件不存在: {edge_file}{hint}")
        
        # 加载节点数据
        node_df = pd.read_csv(node_file)
        
        # 加载边数据
        edge_df = pd.read_csv(edge_file)
        
        # 如果第一次加载，记录特征列名
        if self.feature_columns is None:
            # 排除index、rank_next_quarter、srisk_ratio、srisk_value等非特征列
            exclude_cols = ['index', 'rank_next_quarter', 'srisk_ratio', 'srisk_value']
            self.feature_columns = [col for col in node_df.columns if col not in exclude_cols]
            
            # 构建特征组索引映射
            self._build_feature_group_indices(node_df)
        
        return node_df, edge_df
    
    def _build_feature_group_indices(self, node_df: pd.DataFrame):
        """
        构建特征组到列索引的映射
        
        参数:
            node_df: 节点数据DataFrame
        """
        for group_name, feature_names in self.FEATURE_GROUPS.items():
            indices = []
            for feat_name in feature_names:
                # 处理特征名称可能的变体（列名可能有空格或其他差异）
                matching_cols = [i for i, col in enumerate(self.feature_columns) 
                                if feat_name.lower().replace(' ', '_') in col.lower().replace(' ', '_')]
                if matching_cols:
                    indices.extend(matching_cols)
            self.feature_group_indices[group_name] = sorted(set(indices))
    
    def clean_data(self, node_df: pd.DataFrame, edge_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        数据清洗
        
        参数:
            node_df: 节点数据
            edge_df: 边数据
            
        返回:
            (清洗后的节点数据, 清洗后的边数据)
            
        处理内容:
            1. 处理缺失值
            2. 处理异常值（使用IQR方法）
            3. 移除无效边
        """
        # 复制数据避免修改原始数据
        node_df_clean = node_df.copy()
        edge_df_clean = edge_df.copy()
        
        # 处理节点特征中的缺失值
        feature_data = node_df_clean[self.feature_columns]
        
        if self.imputation_method == 'knn':
            imputer = KNNImputer(n_neighbors=self.n_neighbors)
            feature_data_imputed = imputer.fit_transform(feature_data)
        elif self.imputation_method == 'mean':
            feature_data_imputed = feature_data.fillna(feature_data.mean()).values
        elif self.imputation_method == 'median':
            feature_data_imputed = feature_data.fillna(feature_data.median()).values
        else:
            raise ValueError(f"未知的填补方法: {self.imputation_method}")
        
        # 更新节点数据
        node_df_clean[self.feature_columns] = feature_data_imputed
        
        # 处理异常值（使用IQR方法，但仅对极值进行裁剪）
        for col in self.feature_columns:
            col_idx = self.feature_columns.index(col)
            col_values = feature_data_imputed[:, col_idx]

            # 使用 numpy 计算分位数
            Q1 = np.quantile(col_values, 0.25)
            Q3 = np.quantile(col_values, 0.75)
            IQR = Q3 - Q1

            lower_bound = Q1 - 3 * IQR  # 使用3倍IQR以保留更多数据
            upper_bound = Q3 + 3 * IQR

            feature_data_imputed[:, col_idx] = np.clip(
                col_values, lower_bound, upper_bound
            )
        
        node_df_clean[self.feature_columns] = feature_data_imputed
        
        # 清洗边数据：移除自环和无效节点
        valid_nodes = set(node_df_clean['index'].astype(int))
        edge_df_clean = edge_df_clean[
            (edge_df_clean['Sourceid'].isin(valid_nodes)) & 
            (edge_df_clean['Targetid'].isin(valid_nodes)) &
            (edge_df_clean['Sourceid'] != edge_df_clean['Targetid'])
        ]
        
        return node_df_clean, edge_df_clean
    
    def normalize_features(self, node_df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        特征归一化
        
        参数:
            node_df: 节点数据
            fit: 是否拟合归一化器（True用于训练集，False用于测试集）
            
        返回:
            归一化后的节点数据
            
        说明:
            - 使用Z-score归一化：x' = (x - mean) / std
            - 对每个特征单独进行归一化
        """
        node_df_norm = node_df.copy()
        feature_data = node_df_norm[self.feature_columns].values
        
        if fit:
            feature_data_norm = self.scaler.fit_transform(feature_data)
        else:
            feature_data_norm = self.scaler.transform(feature_data)
        
        node_df_norm[self.feature_columns] = feature_data_norm
        return node_df_norm
    
    def build_adjacency_matrix(self, edge_df: pd.DataFrame, node_df: pd.DataFrame) -> np.ndarray:
        """
        构建邻接矩阵
        
        参数:
            edge_df: 边数据
            node_df: 节点数据（用于确定节点ID到索引的映射）
            
        返回:
            邻接矩阵（numpy数组，shape: [num_nodes, num_nodes]）
            
        说明:
            - 创建无向图（对称矩阵）
            - 边权重归一化到[0,1]区间
            - 确保邻接矩阵的行/列索引与node_df的行索引一致
        """
        num_nodes = len(node_df)
        adj_matrix = np.zeros((num_nodes, num_nodes))
        
        # 使用node_df中的节点ID建立映射（确保与节点特征矩阵对齐）
        node_ids = node_df['index'].astype(int).tolist()
        node_to_idx = {node_id: idx for idx, node_id in enumerate(node_ids)}
        
        # 归一化权重（使用log变换处理大范围权重值）
        if 'Weights' in edge_df.columns and len(edge_df) > 0:
            weights = edge_df['Weights'].values
            # 过滤掉非正值
            weights = np.maximum(weights, 0)
            # 使用log变换避免极端值
            if weights.max() > 0:
                weights_log = np.log1p(weights)  # log(1+x)
                max_val = weights_log.max()
                min_val = weights_log.min()
                if (max_val - min_val) > 1e-8:
                    weights_norm = (weights_log - min_val) / (max_val - min_val)
                else:
                    weights_norm = np.ones(len(edge_df))
            else:
                weights_norm = np.ones(len(edge_df))
        else:
            weights_norm = np.ones(len(edge_df)) if len(edge_df) > 0 else np.array([])
        
        # 填充邻接矩阵（只有当节点ID在node_df中存在时才添加边）
        for idx, row in edge_df.iterrows():
            src = int(row['Sourceid'])
            tgt = int(row['Targetid'])
            if src in node_to_idx and tgt in node_to_idx:
                src_idx = node_to_idx[src]
                tgt_idx = node_to_idx[tgt]
                if idx < len(weights_norm):
                    weight = weights_norm[idx]
                    adj_matrix[src_idx, tgt_idx] = weight
                    adj_matrix[tgt_idx, src_idx] = weight  # 无向图
        
        return adj_matrix
    
    def prepare_temporal_data(self, 
                             start_year: int, 
                             start_quarter: int,
                             num_quarters: int = 3) -> Dict[str, np.ndarray]:
        """
        准备时序数据（t, t-1, t-2季度）
        
        参数:
            start_year: 起始年份
            start_quarter: 起始季度
            num_quarters: 需要加载的季度数量（默认3个：t-2, t-1, t）
            
        返回:
            字典，包含：
            - 'node_features': 节点特征列表（按时间顺序）
            - 'adjacency_matrices': 邻接矩阵列表（按时间顺序）
            - 'ratings': 评级列表（最后一个季度）
            - 'node_ids': 节点ID列表
        """
        node_features_list = []
        adj_matrices_list = []
        ratings_list = []  # 修改：保存所有季度的评级数据
        node_ids_list = []
        
        # 加载指定数量的历史季度数据
        for i in range(num_quarters):
            # 计算目标季度
            target_quarter = start_quarter - (num_quarters - 1 - i)
            target_year = start_year
            
            # 处理跨年情况
            while target_quarter < 1:
                target_quarter += 4
                target_year -= 1
            while target_quarter > 4:
                target_quarter -= 4
                target_year += 1
            
            # 加载数据
            node_df, edge_df = self.load_single_quarter_data(target_year, target_quarter)
            
            # 清洗数据
            node_df_clean, edge_df_clean = self.clean_data(node_df, edge_df)
            
            # 归一化（第一个季度用于fit，后续用transform）
            is_fit = (i == 0)
            node_df_norm = self.normalize_features(node_df_clean, fit=is_fit)
            
            # 提取特征矩阵
            feature_matrix = node_df_norm[self.feature_columns].values
            node_features_list.append(feature_matrix)
            
            # 构建邻接矩阵（传入node_df确保节点ID对齐）
            adj_matrix = self.build_adjacency_matrix(edge_df_clean, node_df_norm)
            adj_matrices_list.append(adj_matrix)
            
            # 提取评级数据（所有季度）
            if 'rank_next_quarter' in node_df_norm.columns:
                ratings = node_df_norm['rank_next_quarter'].values
                # 确保是1维数组（pandas Series的.values应该已经是数组，但确保一下）
                if isinstance(ratings, np.ndarray) and ratings.ndim == 0:
                    # 0维数组（标量），这不应该发生，但处理一下
                    ratings = np.array([ratings.item()])
                elif not isinstance(ratings, np.ndarray):
                    ratings = np.array(ratings)
            else:
                ratings = None
            ratings_list.append(ratings)
            
            # 保存节点ID（最后一个季度的）
            if i == num_quarters - 1:
                node_ids_list = node_df_norm['index'].astype(int).tolist()
        
        return {
            'node_features': node_features_list,  # 列表，每个元素shape: [num_nodes, num_features]
            'adjacency_matrices': adj_matrices_list,  # 列表，每个元素shape: [num_nodes, num_nodes]
            'ratings': ratings_list,  # 修改：列表，每个元素shape: [num_nodes] 或 None
            'node_ids': node_ids_list  # 节点ID列表
        }
    
    def get_feature_group_indices(self, group_name: str) -> List[int]:
        """
        获取指定特征组的索引
        
        参数:
            group_name: 特征组名称（'asset_liability', 'capital_adequacy', etc.）
            
        返回:
            特征索引列表
        """
        return self.feature_group_indices.get(group_name, [])


# ==================== 使用示例 ====================
if __name__ == "__main__":
    # 创建预处理器实例（不传data_path会自动使用相对路径）
    preprocessor = DataPreprocessor(
        data_path=None,  # None表示使用相对路径（自动计算）
        imputation_method='knn',
        normalize_method='zscore',
        n_neighbors=5
    )
    
    print(f"数据路径: {preprocessor.data_path}")
    
    # 准备2016年Q1的数据（需要t-2, t-1, t，即2015Q3, 2015Q4, 2016Q1）
    # 注意：如果数据从2016Q1开始，则从2016Q3开始才能有完整的3个季度数据
    print("加载数据...")
    temporal_data = preprocessor.prepare_temporal_data(
        start_year=2016,
        start_quarter=3,  # 从2016Q3开始，确保有t-2(2016Q1), t-1(2016Q2), t(2016Q3)
        num_quarters=3
    )
    
    print(f"节点特征形状: {[f.shape for f in temporal_data['node_features']]}")
    print(f"邻接矩阵形状: {[adj.shape for adj in temporal_data['adjacency_matrices']]}")
    print(f"特征组索引: {preprocessor.feature_group_indices}")
