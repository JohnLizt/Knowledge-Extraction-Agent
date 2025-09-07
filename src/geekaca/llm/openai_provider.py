"""
OpenAI LLM提供商实现
"""

import os
from typing import List, Dict, Any
import openai
from .base import LLMProvider


class OpenAIProvider(LLMProvider):
    """OpenAI LLM提供商"""
    
    def __init__(self, model: str = "gpt-4o-mini", api_key: str = None, **kwargs):
        """
        初始化OpenAI提供商
        
        Args:
            model: 模型名称
            api_key: API密钥，如果为None则从环境变量获取
            **kwargs: 其他配置参数
        """
        super().__init__(model, **kwargs)
        
        # 设置API密钥
        if api_key:
            openai.api_key = api_key
        elif os.getenv("OPENAI_API_KEY"):
            openai.api_key = os.getenv("OPENAI_API_KEY")
        else:
            raise ValueError("OpenAI API key not provided. Set OPENAI_API_KEY environment variable or pass it as parameter.")
    
    def call_api(self, messages: List[Dict[str, Any]], **kwargs) -> str:
        """
        调用OpenAI API
        
        Args:
            messages: 消息列表
            **kwargs: 其他API参数
            
        Returns:
            str: API响应内容
        """
        try:
            # 设置默认参数
            api_params = {
                "model": self.model,
                "messages": messages,
                "temperature": kwargs.get("temperature", 0.1),
                "max_tokens": kwargs.get("max_tokens", 4000)
            }
            
            # 添加其他参数
            api_params.update({k: v for k, v in kwargs.items() if k not in ["temperature", "max_tokens"]})
            
            response = openai.chat.completions.create(**api_params)
            return response.choices[0].message.content
            
        except Exception as e:
            raise Exception(f"OpenAI API调用失败: {e}")
    
    def supports_images(self) -> bool:
        """
        检查是否支持图像输入
        
        Returns:
            bool: 是否支持图像
        """
        # OpenAI的gpt-4o系列支持图像
        return "gpt-4o" in self.model.lower()
    
