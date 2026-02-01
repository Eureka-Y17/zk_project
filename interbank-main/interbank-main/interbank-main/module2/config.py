"""
模块二配置文件
用于存储LLM API相关配置
"""

# LLM API配置
LLM_CONFIG = {
    # API类型：'local' (本地模型) 或 'api' (API调用)
    'mode': 'local',  # 默认使用本地模型
    
    # 如果使用API，配置以下信息：
    'api_type': 'deepseek',  # 可选: 'deepseek', 'openai', 'custom'
    
    # API密钥（请勿将真实密钥提交到代码仓库）
    'api_key': '',  # 在这里填入您的API密钥
    
    # API端点
    'api_base_url': 'https://api.deepseek.com/v1',  # DeepSeek API端点
    
    # API模型名称
    'api_model_name': 'deepseek-chat',
    
    # 本地模型配置（当mode='local'时使用）
    'local_model_name': 'deepseek-ai/deepseek-bert-base',  # HuggingFace模型名称
    'device': 'cpu',  # 或 'cuda'
    
    # API调用参数
    'max_tokens': 512,
    'temperature': 0.0,  # 提取嵌入时使用0温度
    'timeout': 30,  # 请求超时时间（秒）
}

# 从环境变量读取API密钥（更安全的方式）
import os
if 'DEEPSEEK_API_KEY' in os.environ:
    LLM_CONFIG['api_key'] = os.environ['DEEPSEEK_API_KEY']
elif 'OPENAI_API_KEY' in os.environ:
    LLM_CONFIG['api_key'] = os.environ['OPENAI_API_KEY']
