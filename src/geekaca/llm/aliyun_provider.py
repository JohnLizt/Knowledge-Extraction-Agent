"""
阿里云通义千问 LLM提供商实现
"""

import os
from typing import List, Dict, Any
import openai
from .base import LLMProvider


class AliyunProvider(LLMProvider):
    """阿里云通义千问 LLM提供商"""
    
    def __init__(self, model: str = "qwen-flash", api_key: str = None, **kwargs):
        """
        初始化阿里云通义千问提供商
        
        Args:
            model: 模型名称，可选值：qwen-turbo, qwen-plus, qwen-max
            api_key: API密钥，如果为None则从环境变量获取
            **kwargs: 其他配置参数
        """
        super().__init__(model, **kwargs)
        
        # 设置API密钥
        if api_key:
            self.api_key = api_key
        elif os.getenv("DASHSCOPE_API_KEY"):
            self.api_key = os.getenv("DASHSCOPE_API_KEY")
        else:
            raise ValueError("阿里云通义千问 API key not provided. Set DASHSCOPE_API_KEY environment variable or pass it as parameter.")
        
        # 初始化OpenAI客户端，使用阿里云兼容接口
        self.client = openai.OpenAI(
            api_key=self.api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
    
    def call_api(self, messages: List[Dict[str, Any]], **kwargs) -> str:
        """
        调用阿里云通义千问 API
        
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
                "response_format": {"type": "json_object"}
            }
            
            # 添加其他参数
            api_params.update({k: v for k, v in kwargs.items() if k not in ["response_format"]})
            
            # api_params["messages"] = [{"role": "user", "content": "介绍你自己，json格式返回"}]
            response = self.client.chat.completions.create(**api_params)
            # print(response.choices[0].message.content)

            return response.choices[0].message.content
            
        except Exception as e:
            raise Exception(f"阿里云通义千问 API调用失败: {e}")
    
    def supports_images(self) -> bool:
        """
        检查是否支持图像输入
        
        Returns:
            bool: 是否支持图像
        """
        # 通义千问的qwen-vl系列支持图像
        return "qwen-vl" in self.model.lower()
    
    def format_image_data(self, base64_data: str) -> Dict[str, Any]:
        """
        格式化图像数据为通义千问API所需的格式
        
        Args:
            base64_data: base64编码的图像数据
            
        Returns:
            Dict: 格式化的图像数据
        """
        return {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{base64_data}"
            }
        }
