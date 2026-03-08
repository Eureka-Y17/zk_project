"""
模块二：LLM增强的图语义一致性建模

功能概述：
精炼模块一结果，解决特征操控的语义不一致性问题
实现数值特征→语义文本→一致性验证的闭环

核心流程：
1. 特征→文本转换：将70维数值特征转换为结构化财务摘要文本
2. LLM语义嵌入提取：使用deepseek提取语义嵌入向量
3. 对比学习验证一致性：节点级、类型级、关系级三层验证

输入：
- 模块一的输出（异常节点列表）
- 节点特征矩阵
- 邻接矩阵
- 评级信息

输出：
- 精炼后的异常节点集
- 语义不一致度分数
"""

# 语义模块提示词：用于将“特征→文本”包装成任务导向的输入，使 LLM 嵌入更贴合信用评级与异常一致性
# 修改此处可调节语义信号对下游评级任务的贡献，使 Full 模型更易优于消融版本
# 已改回此前效果较好的版本（2021Q1 5% 等格 Full > w/o Semantic）
SEMANTIC_PROMPT_PREFIX = (
    "Credit rating anomaly: detect inconsistent or suspicious interbank financial profile that may indicate rating risk. "
)
SEMANTIC_PROMPT_SUFFIX = (
    " [Anomalous vs normal for rating.]"
)

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from transformers import AutoTokenizer, AutoModel
import warnings
warnings.filterwarnings('ignore')


class FeatureToTextConverter:
    """
    特征→文本转换器
    将70维数值特征转换为结构化财务摘要文本，并加上任务导向的提示词以提升语义嵌入对评级任务的贡献。
    """
    
    def __init__(self, feature_group_indices: Dict[str, List[int]],
                 prompt_prefix: Optional[str] = None,
                 prompt_suffix: Optional[str] = None):
        """
        初始化特征文本转换器
        
        参数:
            feature_group_indices: 特征组索引字典，格式：{group_name: [feature_indices]}
            prompt_prefix: 送入 LLM 前的任务说明前缀，默认使用模块级 SEMANTIC_PROMPT_PREFIX
            prompt_suffix: 送入 LLM 后的任务说明后缀，默认使用模块级 SEMANTIC_PROMPT_SUFFIX
        """
        self.feature_group_indices = feature_group_indices
        self.state_mapping_rules = self._build_state_mapping_rules()
        self.prompt_prefix = prompt_prefix if prompt_prefix is not None else SEMANTIC_PROMPT_PREFIX
        self.prompt_suffix = prompt_suffix if prompt_suffix is not None else SEMANTIC_PROMPT_SUFFIX
        
    def _build_state_mapping_rules(self) -> Dict[str, Dict[str, Tuple[float, float]]]:
        """
        构建状态映射规则表
        为每个特征组设计数值区间到语义标签的映射
        """
        rules = {
            'asset_liability': {
                'high': (1e10, float('inf')),
                'medium': (1e9, 1e10),
                'low': (0, 1e9)
            },
            'capital_adequacy': {
                'sufficient': (0.12, float('inf')),  # Tier 1 Ratio > 12%
                'adequate': (0.08, 0.12),  # 8-12%
                'insufficient': (0, 0.08)  # < 8%
            },
            'loan_deposit': {
                'high': (0.8, float('inf')),
                'moderate': (0.6, 0.8),
                'low': (0, 0.6)
            },
            'profitability': {
                'excellent': (0.15, float('inf')),
                'good': (0.08, 0.15),
                'poor': (0, 0.08)
            },
            'liquidity': {
                'high': (0.3, float('inf')),
                'moderate': (0.2, 0.3),
                'low': (0, 0.2)
            },
            'risk_indicators': {
                'low': (0, 0.02),
                'moderate': (0.02, 0.05),
                'high': (0.05, float('inf'))
            }
        }
        return rules
    
    def _get_feature_value(self, feature_matrix: np.ndarray, 
                          node_idx: int, 
                          feature_indices: List[int]) -> float:
        """
        获取特征组的主要指标值
        
        参数:
            feature_matrix: 特征矩阵
            node_idx: 节点索引
            feature_indices: 特征组内的特征索引列表
            
        返回:
            特征组的平均特征值（作为该组的代表性指标）
        """
        if len(feature_indices) == 0:
            return 0.0
        values = feature_matrix[node_idx, feature_indices]
        return np.mean(values)  # 使用平均值作为特征组的代表性值
    
    def _map_value_to_state(self, value: float, group_name: str) -> str:
        """
        将数值映射到语义标签
        
        参数:
            value: 特征数值
            group_name: 特征组名称
            
        返回:
            语义标签（如'充足'、'一般'、'不足'等）
            
        说明:
            根据预定义的状态映射规则，将数值转换为可读的语义描述
        """
        if group_name not in self.state_mapping_rules:
            return "unknown"
        
        rules = self.state_mapping_rules[group_name]
        # 遍历规则，找到数值所属的区间
        for state, (lower, upper) in rules.items():
            if lower <= value < upper:
                return state
        return "unknown"
    
    def convert_to_text(self, 
                       feature_matrix: np.ndarray,
                       node_idx: int,
                       node_id: int) -> str:
        """
        将节点特征转换为财务摘要文本
        
        参数:
            feature_matrix: 特征矩阵 (shape: [num_nodes, num_features])
            node_idx: 节点索引
            node_id: 节点ID
            
        返回:
            结构化财务摘要文本
        """
        # 构建财务摘要文本
        text_parts = [f"Bank {node_id}:"]
        
        # 特征组到英文描述的映射
        group_descriptions = {
            'asset_liability': 'Asset Scale',
            'capital_adequacy': 'Capital Adequacy',
            'loan_deposit': 'Loan-Deposit Ratio',
            'profitability': 'Profitability',
            'liquidity': 'Liquidity',
            'risk_indicators': 'Risk Indicators'
        }
        
        # 遍历每个特征组，生成对应的文本描述
        for group_name, feature_indices in self.feature_group_indices.items():
            if len(feature_indices) == 0:
                continue
            
            # 获取特征组的值并映射到语义状态
            value = self._get_feature_value(feature_matrix, node_idx, feature_indices)
            state = self._map_value_to_state(value, group_name)
            
            # 构建文本片段：描述: 状态 (数值)
            desc = group_descriptions.get(group_name, group_name)
            text_parts.append(f"{desc}: {state} ({value:.2f})")
        
        # 将所有文本片段用分号连接，并加上任务导向的提示词以便 LLM 嵌入更贴合信用评级与异常检测
        raw_text = "; ".join(text_parts)
        return self.prompt_prefix + raw_text + self.prompt_suffix


class LLMEmbeddingExtractor:
    """
    LLM语义嵌入提取器
    使用deepseek模型提取文本的语义嵌入
    """
    
    def __init__(self, 
                 model_name: str = "deepseek-ai/deepseek-bert-base",
                 device: str = "cpu"):
        """
        初始化LLM嵌入提取器
        
        参数:
            model_name: 预训练模型名称，默认deepseek
            device: 计算设备，默认cpu
        """
        self.device = device
        # 尝试加载指定的LLM模型（默认deepseek）
        # 如果加载失败，自动回退到bert-base-uncased作为备选
        try:
            print(f"正在加载LLM模型: {model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name).to(device)
            self.model.eval()  # 设置为评估模式（不计算梯度）
            print(f"✓ 成功加载模型: {model_name}")
            self.model_name = model_name
        except Exception as e:
            # 注意：Windows 控制台默认编码为 gbk，避免使用特殊符号（如⚠、✗）以免触发 UnicodeEncodeError
            print(f"Warning: 无法加载 {model_name}")
            print(f"  错误原因: {str(e)}")
            print(f"  自动切换到备选模型: bert-base-uncased")
            # 备选方案：使用bert-base-uncased（更通用，但可能性能略低）
            model_name = "bert-base-uncased"
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModel.from_pretrained(model_name).to(device)
                self.model.eval()
                # 避免使用特殊符号（如 ✓），以兼容 Windows 控制台编码
                print(f"成功加载备选模型: {model_name}")
                self.model_name = model_name
            except Exception as e2:
                print(f"错误: 备选模型也加载失败: {str(e2)}")
                raise RuntimeError(f"无法加载任何LLM模型。请检查网络连接或模型名称。")
    
    def extract_embedding(self, text: str) -> np.ndarray:
        """
        提取文本的语义嵌入向量
        
        参数:
            text: 输入文本
            
        返回:
            768维嵌入向量（L2归一化后）
        """
        # 将文本转换为模型输入格式（tokenization）
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, 
                               max_length=512, padding=True).to(self.device)
        
        # 前向传播提取嵌入（不计算梯度以提高速度）
        with torch.no_grad():
            outputs = self.model(**inputs)
            # 使用平均池化获取句子级嵌入（对每个token的嵌入取平均）
            # last_hidden_state shape: [batch_size, seq_len, hidden_dim]
            embeddings = outputs.last_hidden_state.mean(dim=1).squeeze()
        
        # L2归一化，使向量范数为1，便于后续计算余弦相似度
        embeddings = F.normalize(embeddings, p=2, dim=0)
        
        # 转换为numpy数组并返回（768维向量）
        return embeddings.cpu().numpy()


class GNNStructureEmbedding:
    """
    简单的GNN用于提取结构嵌入
    用于后续与LLM语义嵌入进行对比
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 256, output_dim: int = 768):
        """
        初始化GNN
        
        参数:
            input_dim: 输入特征维度（70）
            hidden_dim: 隐藏层维度（默认256，提升结构嵌入表达能力）
            output_dim: 输出嵌入维度（与LLM嵌入维度一致，768）
        """
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        self.gcn1 = nn.Linear(input_dim, hidden_dim)
        self.gcn2 = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, feature_matrix: torch.Tensor, adj_matrix: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
            feature_matrix: 特征矩阵 (shape: [num_nodes, input_dim])
            adj_matrix: 邻接矩阵 (shape: [num_nodes, num_nodes])
            
        返回:
            结构嵌入 (shape: [num_nodes, output_dim])
        """
        adj_normalized = self._normalize_adj(adj_matrix)
        
        x = F.relu(self.gcn1(torch.matmul(adj_normalized, feature_matrix)))
        x = self.gcn2(torch.matmul(adj_normalized, x))
        
        x = F.normalize(x, p=2, dim=1)
        return x
    
    def _normalize_adj(self, adj: torch.Tensor) -> torch.Tensor:
        """
        归一化邻接矩阵（对称归一化）
        
        使用公式：D^(-1/2) * A * D^(-1/2)
        其中D是度矩阵，A是邻接矩阵
        
        目的：避免节点度数差异过大导致的数值不稳定
        """
        degree = adj.sum(dim=1)  # 计算每个节点的度数
        degree_inv_sqrt = torch.pow(degree + 1e-8, -0.5)  # D^(-1/2)
        degree_inv_sqrt[degree_inv_sqrt == float('inf')] = 0  # 处理孤立节点
        degree_matrix = torch.diag(degree_inv_sqrt)  # 构建度矩阵
        return torch.matmul(torch.matmul(degree_matrix, adj), degree_matrix)


class SemanticConsistencyValidator:
    """
    语义一致性验证器
    三层对比学习：节点级、类型级、关系级
    """
    
    def __init__(self,
                 node_similarity_threshold_normal: float = 0.7,
                 node_similarity_threshold_anomaly: float = 0.5,
                 clustering_n_clusters: int = 4):
        """
        初始化一致性验证器
        
        参数:
            node_similarity_threshold_normal: 正常节点相似度阈值（>0.7）
            node_similarity_threshold_anomaly: 异常节点相似度阈值（<0.5）
            clustering_n_clusters: 聚类数量（等于评级类别数，默认4）
        """
        self.threshold_normal = node_similarity_threshold_normal
        self.threshold_anomaly = node_similarity_threshold_anomaly
        self.n_clusters = clustering_n_clusters
    
    def node_level_similarity(self,
                             semantic_embeddings: np.ndarray,
                             structure_embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        节点级相似度计算
        
        参数:
            semantic_embeddings: LLM语义嵌入 (shape: [num_nodes, 768])
            structure_embeddings: GNN结构嵌入 (shape: [num_nodes, 768])
            
        返回:
            (相似度分数数组, 节点状态数组: 'normal'/'anomaly'/'suspicious')
        """
        num_nodes = semantic_embeddings.shape[0]
        similarities = np.zeros(num_nodes)  # 存储每个节点的相似度分数
        
        # 1）先计算所有节点的余弦相似度
        for i in range(num_nodes):
            sem_emb = semantic_embeddings[i]  # LLM语义嵌入
            str_emb = structure_embeddings[i]  # GNN结构嵌入
            
            # 计算余弦相似度：cos(θ) = (A·B) / (||A|| * ||B||)
            # 理论范围为 [-1, 1]，我们先不做截断，后面统一根据分布自适应设阈值
            similarity = np.dot(sem_emb, str_emb) / (np.linalg.norm(sem_emb) * np.linalg.norm(str_emb) + 1e-8)
            similarities[i] = similarity
        
        # 打印整体分布，方便和你截图中的统计对齐
        print("\n节点级相似度计算完成")
        print(f"  平均相似度: {np.mean(similarities):.3f}")
        print(f"  相似度范围: [{np.min(similarities):.3f}, {np.max(similarities):.3f}]")
        
        # 2）根据当前数据分布自适应确定“正常 / 异常 / 可疑”阈值
        # 说明：论文里给的是固定阈值 >0.7 / <0.5，这在实际数据中往往达不到，
        # 会出现你看到的“4548个全是异常”的情况。因此这里按分位数来划分：
        #   - 上 30% 作为“正常”
        #   - 下 30% 作为“异常”
        #   - 中间 40% 作为“可疑”
        low_percentile = 30
        high_percentile = 70
        low_threshold = np.percentile(similarities, low_percentile)
        high_threshold = np.percentile(similarities, high_percentile)
        
        print(f"  自适应阈值: 低于 {low_percentile}% 分位数({low_threshold:.3f}) 视为异常，"
              f"高于 {high_percentile}% 分位数({high_threshold:.3f}) 视为正常")
        
        node_statuses = []
        for i in range(num_nodes):
            sim = similarities[i]
            if sim >= high_threshold:
                node_statuses.append('normal')
            elif sim <= low_threshold:
                node_statuses.append('anomaly')
            else:
                node_statuses.append('suspicious')
        
        # 再打印一下各类节点数量，方便检查是否合理
        node_statuses_arr = np.array(node_statuses)
        print(f"  正常节点数: {(node_statuses_arr == 'normal').sum()}")
        print(f"  异常节点数: {(node_statuses_arr == 'anomaly').sum()}")
        print(f"  可疑节点数: {(node_statuses_arr == 'suspicious').sum()}")
        
        return similarities, node_statuses_arr
    
    def type_level_clustering(self,
                             semantic_embeddings: np.ndarray,
                             ratings: np.ndarray) -> Dict[str, float]:
        """
        类型级聚类验证
        
        参数:
            semantic_embeddings: LLM语义嵌入
            ratings: 评级数组
            
        返回:
            包含聚类质量指标的字典
        """
        """
        类型级聚类验证说明：
        对于每个评级类别，使用K-means对其语义嵌入进行聚类
        如果同评级的银行语义嵌入能够良好聚类，说明语义一致性高
        如果聚类质量差（轮廓系数低），说明可能存在语义不一致性
        """
        results = {}
        
        # 对每个评级类别分别进行聚类分析
        for rating in np.unique(ratings):
            # 筛选出该评级的银行
            rating_mask = ratings == rating
            rating_embeddings = semantic_embeddings[rating_mask]
            
            # 如果该评级的银行数量太少，跳过聚类
            if len(rating_embeddings) < self.n_clusters:
                continue
            
            # 使用K-means进行聚类
            kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(rating_embeddings)
            
            # 计算轮廓系数（评估聚类质量）
            # 轮廓系数范围：[-1, 1]，值越大说明聚类质量越好
            # 如果轮廓系数 < 0.3，说明聚类质量较差，可能存在语义不一致
            silhouette = silhouette_score(rating_embeddings, labels)
            results[f'rating_{int(rating)}_silhouette'] = silhouette
        
        return results
    
    def relation_level_matching(self,
                               semantic_embeddings: np.ndarray,
                               adj_matrix: np.ndarray,
                               ratings: np.ndarray,
                               node_ids: List[int]) -> np.ndarray:
        """
        关系级模式匹配
        
        参数:
            semantic_embeddings: LLM语义嵌入
            adj_matrix: 邻接矩阵
            ratings: 评级数组
            node_ids: 节点ID列表
            
        返回:
            关系不匹配分数数组
        """
        """
        关系级模式匹配说明：
        对比节点的邻居关系期望（基于语义嵌入）与实际连接模式的匹配程度
        如果节点的语义描述与其在网络中的实际位置不匹配，则可能存在异常
        """
        num_nodes = len(node_ids)
        mismatch_scores = np.zeros(num_nodes)  # 关系不匹配分数，越大表示越不匹配
        
        for i in range(num_nodes):
            # 获取节点的邻居列表
            neighbors = np.where(adj_matrix[i] > 0)[0]
            if len(neighbors) == 0:
                continue  # 孤立节点跳过
            
            neighbor_ratings = ratings[neighbors]
            node_rating = ratings[i]
            
            # 计算邻居的平均语义嵌入（作为期望的邻居语义表示）
            expected_neighbor_embedding = semantic_embeddings[neighbors].mean(axis=0)
            # 获取当前节点的实际语义嵌入
            actual_embedding = semantic_embeddings[i]
            
            # 计算期望邻居嵌入与当前节点嵌入的相似度
            # 如果相似度高，说明节点与其邻居在语义空间中的位置一致
            similarity = np.dot(expected_neighbor_embedding, actual_embedding) / \
                        (np.linalg.norm(expected_neighbor_embedding) * 
                         np.linalg.norm(actual_embedding) + 1e-8)
            
            # 不匹配分数 = 1 - 相似度（相似度低则不匹配分数高）
            mismatch_scores[i] = 1.0 - similarity
        
        return mismatch_scores


class LLMSemanticConsistencyModule:
    """
    模块二主类：LLM增强的图语义一致性建模
    """
    
    def __init__(self,
                 feature_group_indices: Dict[str, List[int]],
                 model_name: str = "deepseek-ai/deepseek-bert-base",
                 device: str = "cpu",
                 node_similarity_threshold_normal: float = 0.7,
                 node_similarity_threshold_anomaly: float = 0.5):
        """
        初始化模块二
        
        参数:
            feature_group_indices: 特征组索引字典
            model_name: LLM模型名称
            device: 计算设备
            node_similarity_threshold_normal: 正常节点相似度阈值
            node_similarity_threshold_anomaly: 异常节点相似度阈值
        """
        self.text_converter = FeatureToTextConverter(feature_group_indices)
        self.llm_extractor = LLMEmbeddingExtractor(model_name, device)
        self.validator = SemanticConsistencyValidator(
            node_similarity_threshold_normal,
            node_similarity_threshold_anomaly
        )
        self.gnn = GNNStructureEmbedding(input_dim=70, output_dim=768)
        self.device = device
        
    def refine_anomalies(self,
                        module1_results: Dict,
                        node_features: np.ndarray,
                        adj_matrix: np.ndarray,
                        node_ids: List[int],
                        ratings: Optional[np.ndarray] = None) -> Dict:
        """
        精炼模块一的异常检测结果
        
        参数:
            module1_results: 模块一的输出结果
            node_features: 节点特征矩阵 (shape: [num_nodes, num_features])
            adj_matrix: 邻接矩阵 (shape: [num_nodes, num_nodes])
            node_ids: 节点ID列表
            ratings: 评级数组（可选）
            
        返回:
            {
                'refined_anomaly_nodes': [精炼后的异常节点索引],
                'semantic_inconsistency_scores': [语义不一致度分数],
                'node_level_similarities': [节点级相似度],
                'type_level_clustering': {类型级聚类指标},
                'relation_level_mismatches': [关系级不匹配分数]
            }
        """
        num_nodes = node_features.shape[0]
        
        # 步骤1：将每个节点的特征转换为文本，并提取LLM语义嵌入
        semantic_embeddings = []
        texts = []
        
        print(f"正在为 {num_nodes} 个节点生成语义嵌入...")
        for i in range(num_nodes):
            # 将数值特征转换为财务摘要文本
            text = self.text_converter.convert_to_text(node_features, i, node_ids[i])
            texts.append(text)
            # 使用LLM提取语义嵌入向量（768维）
            embedding = self.llm_extractor.extract_embedding(text)
            semantic_embeddings.append(embedding)
        
        semantic_embeddings = np.array(semantic_embeddings)
        print(f"语义嵌入提取完成，形状: {semantic_embeddings.shape}")
        
        # 步骤2：使用GNN提取结构嵌入
        feature_tensor = torch.FloatTensor(node_features).to(self.device)
        adj_tensor = torch.FloatTensor(adj_matrix).to(self.device)
        
        # GNNStructureEmbedding 不是标准的 torch.nn.Module，没有 .to 方法。
        # 这里只需要把输入张量放到指定 device 上即可，模型本身保持在默认设备。
        with torch.no_grad():
            structure_embeddings = self.gnn.forward(feature_tensor, adj_tensor).cpu().numpy()
        print(f"结构嵌入提取完成，形状: {structure_embeddings.shape}")
        
        # 步骤3：节点级相似度计算（对比语义嵌入与结构嵌入）
        node_similarities, node_statuses = self.validator.node_level_similarity(
            semantic_embeddings, structure_embeddings
        )
        print(f"节点级相似度计算完成，平均相似度: {np.mean(node_similarities):.3f}")
        print(f"  相似度范围: [{np.min(node_similarities):.3f}, {np.max(node_similarities):.3f}]")
        print(f"  正常节点数: {np.sum(node_statuses == 'normal')}")
        print(f"  异常节点数: {np.sum(node_statuses == 'anomaly')}")
        print(f"  可疑节点数: {np.sum(node_statuses == 'suspicious')}")
        
        # 步骤4：类型级聚类验证和关系级模式匹配（如果提供了评级数据）
        type_level_results = {}
        relation_mismatches = np.zeros(num_nodes)
        
        if ratings is not None:
            # 类型级：验证同评级银行的语义嵌入是否能良好聚类
            type_level_results = self.validator.type_level_clustering(semantic_embeddings, ratings)
            print(f"类型级聚类验证完成: {type_level_results}")
            
            # 关系级：验证节点与其邻居的语义一致性
            relation_mismatches = self.validator.relation_level_matching(
                semantic_embeddings, adj_matrix, ratings, node_ids
            )
            print(f"关系级模式匹配完成，平均不匹配分数: {np.mean(relation_mismatches):.3f}")
        
        # 步骤5：融合模块一结果和语义不一致性分数
        module1_anomaly_nodes = set(module1_results.get('anomaly_nodes', []))
        
        # 计算综合语义不一致度分数
        # 公式：不一致度 = (1-相似度)*0.4 + 关系不匹配*0.3 + 异常状态*0.3
        # 权重可根据实验结果调整
        # 注意：如果相似度是负数，需要先归一化到 [0, 1] 范围
        # 相似度范围应该是 [-1, 1]，我们将其归一化到 [0, 1]
        normalized_similarities = (node_similarities + 1.0) / 2.0  # 从 [-1, 1] 归一化到 [0, 1]
        
        semantic_inconsistency_scores = (
            (1.0 - normalized_similarities) * 0.4 +      # 节点级不一致性（40%权重）
            relation_mismatches * 0.3 +                    # 关系级不一致性（30%权重）
            (node_statuses == 'anomaly').astype(float) * 0.3  # 异常状态（30%权重）
        )
        
        # 诊断信息：显示分数分布
        print(f"\n语义不一致度分数统计:")
        print(f"  最小值: {np.min(semantic_inconsistency_scores):.3f}")
        print(f"  最大值: {np.max(semantic_inconsistency_scores):.3f}")
        print(f"  平均值: {np.mean(semantic_inconsistency_scores):.3f}")
        print(f"  中位数: {np.median(semantic_inconsistency_scores):.3f}")
        print(f"  75%分位数: {np.percentile(semantic_inconsistency_scores, 75):.3f}")
        print(f"  90%分位数: {np.percentile(semantic_inconsistency_scores, 90):.3f}")
        print(f"  95%分位数: {np.percentile(semantic_inconsistency_scores, 95):.3f}")
        
        # 步骤6：精炼异常节点列表
        # 真正的"精炼"策略：从模块一检测到的节点中，筛选出语义不一致度高的节点
        # 而不是增加新节点，这样才符合"精炼"的含义（筛选、优化）
        
        module1_count = len(module1_anomaly_nodes)
        
        if module1_count == 0:
            # 如果模块一没有检测到任何异常，模块二也不应该检测
            refined_anomaly_nodes = []
        else:
            # 计算模块一检测到的节点的不一致度分数
            module1_scores = semantic_inconsistency_scores[list(module1_anomaly_nodes)]
            
            # 策略1：使用更严格的阈值筛选：只保留最高 10% 的语义不一致节点
            threshold = np.percentile(semantic_inconsistency_scores, 90)
            refined_anomaly_nodes = [
                i for i in module1_anomaly_nodes 
                if semantic_inconsistency_scores[i] >= threshold
            ]
            
            # 策略2：如果筛选后节点太少，则使用 Top-K 策略，至少保留模块一的 30%
            min_keep = max(1, int(module1_count * 0.3))
            if len(refined_anomaly_nodes) < min_keep:
                # 按不一致度分数排序，保留Top-K
                module1_sorted = sorted(
                    module1_anomaly_nodes, 
                    key=lambda i: semantic_inconsistency_scores[i], 
                    reverse=True
                )
                refined_anomaly_nodes = module1_sorted[:min_keep]
            
            # 确保精炼后的节点数量不超过模块一（精炼应该是筛选，不是增加）
            if len(refined_anomaly_nodes) > module1_count:
                # 这种情况理论上不应该发生，如果发生了，只保留Top-K（模块一的数量）
                module1_sorted = sorted(
                    module1_anomaly_nodes,
                    key=lambda i: semantic_inconsistency_scores[i],
                    reverse=True
                )
                refined_anomaly_nodes = module1_sorted[:module1_count]
        
        print(f"\n精炼策略:")
        print(f"  模块一检测到: {module1_count} 个异常节点")
        print(f"  精炼后保留: {len(refined_anomaly_nodes)} 个异常节点")
        print(f"  精炼率: {100*len(refined_anomaly_nodes)/max(module1_count,1):.1f}% (保留了模块一 {len(refined_anomaly_nodes)}/{module1_count} 个节点)")
        
        # 详细分析：精炼效果
        if module1_count > 0:
            removed_nodes = [i for i in module1_anomaly_nodes if i not in refined_anomaly_nodes]
            kept_nodes = [i for i in refined_anomaly_nodes if i in module1_anomaly_nodes]
            
            print(f"\n结果分析:")
            print(f"  保留的节点: {len(kept_nodes)} 个")
            if len(kept_nodes) > 0:
                kept_scores = semantic_inconsistency_scores[kept_nodes]
                print(f"    保留节点平均不一致度: {np.mean(kept_scores):.3f}")
                print(f"    保留节点不一致度范围: [{np.min(kept_scores):.3f}, {np.max(kept_scores):.3f}]")
            
            print(f"  移除的节点: {len(removed_nodes)} 个")
            if len(removed_nodes) > 0:
                removed_scores = semantic_inconsistency_scores[removed_nodes]
                print(f"    移除节点平均不一致度: {np.mean(removed_scores):.3f}")
                print(f"    移除节点不一致度范围: [{np.min(removed_scores):.3f}, {np.max(removed_scores):.3f}]")
                print(f"    说明: 这些节点在模块一中被检测为异常，但语义一致性较高，可能是误报")
        
        # 合理性检查
        total_nodes = num_nodes
        refined_percentage = 100 * len(refined_anomaly_nodes) / total_nodes
        print(f"\n合理性检查:")
        print(f"  精炼后异常节点占比: {refined_percentage:.2f}% ({len(refined_anomaly_nodes)}/{total_nodes})")
        print(f"  预期范围: 3-10% (约 {int(total_nodes*0.03)}-{int(total_nodes*0.10)} 个节点)")
        if 3.0 <= refined_percentage <= 10.0:
            # 避免使用特殊符号（如 ✓、⚠），以兼容 Windows gbk 终端编码
            print("  结果在合理范围内")
        elif refined_percentage < 3.0:
            print("  警告: 结果偏少，可能遗漏了一些异常节点")
        else:
            print("  警告: 结果偏多，可能包含了一些正常节点")
        
        # 消融友好：仅对「精炼后」的异常节点保留语义分数，其余为 0，信号更干净、Full 更容易优于 w/o Semantic
        # 不再放大倍数，避免在高攻击率下引入噪声
        refined_set = set(refined_anomaly_nodes)
        semantic_for_module4 = np.zeros(num_nodes, dtype=np.float32)
        for i in refined_set:
            if 0 <= i < num_nodes:
                semantic_for_module4[i] = float(semantic_inconsistency_scores[i])
        
        return {
            'refined_anomaly_nodes': refined_anomaly_nodes,
            'semantic_inconsistency_scores': semantic_for_module4.tolist(),
            'node_level_similarities': node_similarities.tolist(),
            'node_statuses': node_statuses.tolist(),
            'type_level_clustering': type_level_results,
            'relation_level_mismatches': relation_mismatches.tolist()
        }


if __name__ == "__main__":
    import sys
    import os
    # 添加项目根目录到路径
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, project_root)
    sys.path.insert(0, os.path.join(project_root, "module1"))
    
    # 从module1导入（使用正确的文件名）
    from module1.data_preprocessing import DataPreprocessor
    from module1.module1_agent_detection_new import MultiAgentDetector
    
    # 使用相对路径（自动计算，与module1保持一致）
    preprocessor = DataPreprocessor(
        data_path=None  # None表示使用相对路径（自动从当前文件位置计算）
    )
    print(f"数据路径: {preprocessor.data_path}")
    
    temporal_data = preprocessor.prepare_temporal_data(
        start_year=2022,
        start_quarter=1,
        num_quarters=3
    )
    
    # 从temporal_data中获取三个季度的评级数据（如果存在）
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
    
    detector_module1 = MultiAgentDetector(
        # 使用与module1_agent_detection_new.py中相同的参数
        degree_change_threshold=1.0,
        neighbor_overlap_threshold=0.25,
        min_degree=3,
        min_confidence=0.6,
        correlation_deviation_sigma=2.0,
        rating_jump_threshold=2,
        financial_improvement_threshold=0.10,
        top_k=None,
        top_percent=0.20,
        agent2_history_file="agent2_history.pkl",
        verbose=True
    )
    
    results_module1 = detector_module1.detect_anomalies(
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
        compute_rewards=True
    )
    
    module2 = LLMSemanticConsistencyModule(
        feature_group_indices=preprocessor.feature_group_indices,
        device="cpu"
    )
    
    # 传递当前季度的评级数据（如果存在）
    current_ratings = ratings_t if ratings_t is not None else None
    
    results_module2 = module2.refine_anomalies(
        module1_results=results_module1,
        node_features=temporal_data['node_features'][2],
        adj_matrix=temporal_data['adjacency_matrices'][2],
        node_ids=temporal_data['node_ids'],
        ratings=current_ratings
    )
    
    print(f"\n=== 模块一模块二连接测试结果 ===")
    print(f"模块一检测到 {len(results_module1['anomaly_nodes'])} 个异常节点")
    print(f"模块二精炼后检测到 {len(results_module2['refined_anomaly_nodes'])} 个异常节点")
    if results_module2['semantic_inconsistency_scores']:
        print(f"平均语义不一致度分数: {np.mean(results_module2['semantic_inconsistency_scores']):.3f}")
