"""
LLM API封装器
支持本地模型和API调用两种方式
"""

import numpy as np
from typing import Optional
import warnings

try:
    from transformers import AutoTokenizer, AutoModel
    import torch
    import torch.nn.functional as F
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    warnings.warn("transformers库未安装，无法使用本地模型")

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False
    warnings.warn("requests库未安装，无法使用API调用")


class LLMEmbeddingExtractor:
    """
    LLM语义嵌入提取器
    支持两种模式：
    1. 本地模型模式：从HuggingFace加载模型（不需要API密钥）
    2. API模式：通过API调用获取嵌入（需要API密钥）
    """
    
    def __init__(self, 
                 model_name: str = "deepseek-ai/deepseek-bert-base",
                 device: str = "cpu",
                 api_mode: bool = False,
                 api_key: Optional[str] = None,
                 api_base_url: Optional[str] = None):
        """
        初始化LLM嵌入提取器
        
        参数:
            model_name: 预训练模型名称（本地模式）或API模型名称（API模式）
            device: 计算设备（仅本地模式有效）
            api_mode: 是否使用API模式（True=API调用，False=本地模型）
            api_key: API密钥（API模式必需）
            api_base_url: API端点URL（API模式可选）
        """
        self.api_mode = api_mode
        self.api_key = api_key
        self.api_base_url = api_base_url or "https://api.deepseek.com/v1"
        self.model_name = model_name
        self.device = device
        
        if api_mode:
            # API模式初始化
            if not api_key:
                raise ValueError("API模式需要提供api_key参数")
            if not REQUESTS_AVAILABLE:
                raise ImportError("API模式需要安装requests库: pip install requests")
            print(f"使用API模式，端点: {self.api_base_url}")
        else:
            # 本地模型模式初始化
            if not TRANSFORMERS_AVAILABLE:
                raise ImportError("本地模型模式需要安装transformers库: pip install transformers torch")
            
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModel.from_pretrained(model_name).to(device)
                self.model.eval()
                print(f"成功加载本地模型: {model_name}")
            except Exception as e:
                print(f"Warning: Could not load {model_name}, using alternative model")
                # 备选方案：使用bert-base-uncased
                model_name = "bert-base-uncased"
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModel.from_pretrained(model_name).to(device)
                self.model.eval()
    
    def extract_embedding(self, text: str) -> np.ndarray:
        """
        提取文本的语义嵌入向量
        
        参数:
            text: 输入文本
            
        返回:
            768维嵌入向量（L2归一化后）
        """
        if self.api_mode:
            return self._extract_embedding_api(text)
        else:
            return self._extract_embedding_local(text)
    
    def _extract_embedding_local(self, text: str) -> np.ndarray:
        """本地模型模式：从本地加载的模型提取嵌入"""
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, 
                               max_length=512, padding=True).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            embeddings = outputs.last_hidden_state.mean(dim=1).squeeze()
        
        embeddings = F.normalize(embeddings, p=2, dim=0)
        return embeddings.cpu().numpy()
    
    def _extract_embedding_api(self, text: str) -> np.ndarray:
        """
        API模式：通过API调用获取嵌入
        
        注意：这里需要根据实际API的响应格式进行调整
        DeepSeek API返回的嵌入格式可能不同，需要适配
        """
        # 示例：调用DeepSeek API（需要根据实际API文档调整）
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        # 注意：不同API的请求格式可能不同
        # 这里提供一个通用示例，需要根据实际API文档调整
        payload = {
            "model": self.model_name,
            "input": text,
            "encoding_format": "float"  # 可能需要调整为实际API支持的格式
        }
        
        try:
            response = requests.post(
                f"{self.api_base_url}/embeddings",
                headers=headers,
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            result = response.json()
            
            # 提取嵌入向量（根据API实际返回格式调整）
            if "data" in result and len(result["data"]) > 0:
                embedding = np.array(result["data"][0]["embedding"])
            else:
                raise ValueError(f"API返回格式异常: {result}")
            
            # L2归一化
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            
            return embedding.astype(np.float32)
            
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"API调用失败: {e}")
        except KeyError as e:
            raise ValueError(f"API返回格式错误，缺少字段: {e}")
