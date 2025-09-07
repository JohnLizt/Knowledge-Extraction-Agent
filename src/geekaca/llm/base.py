"""
LLM提供商抽象基类
定义统一的LLM接口
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional


class LLMProvider(ABC):
    """LLM提供商抽象基类"""
    
    def __init__(self, model: str, **kwargs):
        """
        初始化LLM提供商
        
        Args:
            model: 模型名称
            **kwargs: 其他配置参数
        """
        self.model = model
        self.config = kwargs
    
    @abstractmethod
    def call_api(self, messages: List[Dict[str, Any]], **kwargs) -> str:
        """
        调用LLM API
        
        Args:
            messages: 消息列表，格式为 [{"role": "user", "content": "..."}]
            **kwargs: 其他API参数
            
        Returns:
            str: API响应内容
        """
        pass
    
    @abstractmethod
    def supports_images(self) -> bool:
        """
        检查是否支持图像输入
        
        Returns:
            bool: 是否支持图像
        """
        pass
    
    @abstractmethod
    def format_image_data(self, base64_data: str) -> Dict[str, Any]:
        """
        格式化图像数据为API所需的格式
        
        Args:
            base64_data: base64编码的图像数据
            
        Returns:
            Dict: 格式化的图像数据
        """
        pass
    
    def build_messages(self, text: str, images_data: List[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        构建消息列表
        
        Args:
            text: 文本内容
            images_data: 图像数据列表
            
        Returns:
            List[Dict]: 消息列表
        """
        content = [{"type": "text", "text": text}]
        
        # if images_data and self.supports_images():
        #     content.extend(images_data)
        
        return [
            {
                "role": "system",
                "content": "你是一个专业的题目提取助手，能够从文档中准确提取题目信息并返回JSON格式的结果。如果文档包含图像，请仔细分析图像内容来提取题目。"
            },
            {
                "role": "user",
                "content": content
            }
        ]
