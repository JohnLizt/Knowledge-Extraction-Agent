from __future__ import annotations

import json
from typing import List, Optional, Dict, Any
from pathlib import Path

from geekaca.schemas.question_schema import Question
from geekaca.schemas.knowledge_schema import KnowledgePoint
from geekaca.llm import LLMProvider, OpenAIProvider


class ImageAgent:
    """Agent responsible for judging the correlation between images and questions."""

    def __init__(self, llm_provider: Optional[LLMProvider] = None):
        """
        初始化ImageAgent
        
        Args:
            llm_provider: LLM提供商实例，如果为None则使用默认的OpenAI提供商
        """
        
        # 设置LLM提供商
        if llm_provider:
            self.llm_provider = llm_provider
        else:
            # 使用默认的OpenAI提供商
            self.llm_provider = OpenAIProvider(model="gpt-4o")
        
        # 加载提示词模板
        self.prompt_template = self._load_prompt_template()
    
    def _load_prompt_template(self) -> str:
        """
        加载提示词模板文件
        
        Returns:
            str: 提示词模板内容
        """
        try:
            # 获取当前文件所在目录
            current_dir = Path(__file__).parent
            prompt_file = current_dir / "prompt.md"
            
            if prompt_file.exists():
                with open(prompt_file, 'r', encoding='utf-8') as f:
                    return f.read()
            else:
                raise FileNotFoundError(f"提示词文件不存在: {prompt_file}")
        except Exception as e:
            print(f"⚠️ 加载提示词文件失败: {e}")
            raise
    
    def judge_image_question_correlation(self, image_data: str, questions: List[Question]) -> Dict[str, Any]:
        """
        判断图片与题目的相关性
        
        Args:
            image_data: base64编码的图片数据
            questions: 题目列表
            
        Returns:
            Dict: 一个最相关的题目索引，包含question_index, confidence, reason的字典
        """
        try:
            if not questions:
                return {
                    "question_index": -1,
                    "confidence": 0.0,
                    "reason": "没有提供题目列表"
                }

            # 准备题目列表文本
            questions_text = self._format_questions_list(questions)
            
            # 构建输入文本
            input_text = self.prompt_template.format(questions_list=questions_text)
            
            # 准备图像数据
            input_image = [self.llm_provider.format_image_data(image_data)]
            
            # 调用LLM API
            response = self._call_llm_api(input_text, input_image)
            
            # 解析响应
            result = self._parse_llm_response(response)
            
            return result
            
        except Exception as e:
            print(f"❌ 图片题目相关性判断失败: {e}")
            return {
                "question_index": -1,
                "confidence": 0.0,
                "reason": f"处理失败: {e}"
            }
    
    def judge_image_knowledge_correlation(self, image_data: str, knowledge_points: List[KnowledgePoint]) -> Dict[str, Any]:
        """
        判断图片与知识点的相关性
        
        Args:
            image_data: base64编码的图片数据
            knowledge_points: 知识点列表
            
        Returns:
            Dict: 一个最相关的知识点索引，包含knowledge_index, confidence, reason的字典
        """
        try:
            if not knowledge_points:
                return {
                    "knowledge_index": -1,
                    "confidence": 0.0,
                    "reason": "没有提供知识点列表"
                }

            # 准备知识点列表文本
            knowledge_text = self._format_knowledge_list(knowledge_points)
            
            # 构建输入文本
            input_text = self.prompt_template.format(questions_list=knowledge_text)
            
            # 准备图像数据
            input_image = [self.llm_provider.format_image_data(image_data)]
            
            # 调用LLM API
            response = self._call_llm_api(input_text, input_image)
            
            # 解析响应
            result = self._parse_llm_response_for_knowledge(response)
            
            return result
            
        except Exception as e:
            print(f"❌ 图片知识点相关性判断失败: {e}")
            return {
                "knowledge_index": -1,
                "confidence": 0.0,
                "reason": f"处理失败: {e}"
            }
    
    def _format_questions_list(self, questions: List[Question]) -> str:
        """
        格式化题目列表为文本
        
        Args:
            questions: 题目列表
            
        Returns:
            str: 格式化后的题目文本
        """
        questions_text = ""
        
        for i, question in enumerate(questions):
            questions_text += f"题目 {i}:\n"
            questions_text += f"  题干: {question.stem}\n"
            
            if question.description:
                questions_text += f"  描述: {question.description}\n"
            
            if question.options:
                questions_text += f"  选项: {question.options}\n"
            
            if question.answer:
                questions_text += f"  答案: {question.answer}\n"
            
            questions_text += "\n"
        
        return questions_text
    
    def _format_knowledge_list(self, knowledge_points: List[KnowledgePoint]) -> str:
        """
        格式化知识点列表为文本
        
        Args:
            knowledge_points: 知识点列表
            
        Returns:
            str: 格式化后的知识点文本
        """
        knowledge_text = ""
        
        for i, kp in enumerate(knowledge_points):
            knowledge_text += f"知识点 {i}:\n"
            knowledge_text += f"  标题: {kp.title}\n"
            knowledge_text += f"  内容: {kp.content}\n"
            knowledge_text += "\n"
        
        return knowledge_text
    
    def _call_llm_api(self, input_text: str, input_image: List[dict]) -> str:
        """
        调用LLM API
        
        Args:
            input_text: 输入文本
            images_data: 图像数据列表
            
        Returns:
            str: API响应
        """
        try:
            # 使用LLM提供商构建消息
            messages = self.llm_provider.build_messages(input_text, input_image)
            
            # 调用API
            response = self.llm_provider.call_api(messages)
            
            return response
            
        except Exception as e:
            print(f"❌ LLM API调用失败: {e}")
            raise
    
    def _parse_llm_response(self, response: str) -> Dict[str, Any]:
        """
        解析LLM响应
        
        Args:
            response: LLM API响应
            
        Returns:
            Dict: 解析后的结果
        """
        try:
            # 清理响应文本，提取JSON部分
            response = response.strip()
            if response.startswith("```json"):
                response = response[7:]
            if response.endswith("```"):
                response = response[:-3]
            response = response.strip()
            
            # 解析JSON
            result = json.loads(response)
            
            # 验证必要字段
            required_fields = ["question_index", "confidence", "reason"]
            for field in required_fields:
                if field not in result:
                    raise ValueError(f"缺少必要字段: {field}")
            
            # 验证数据类型
            if not isinstance(result["question_index"], int):
                raise ValueError("question_index必须是整数")
            
            if not isinstance(result["confidence"], (int, float)):
                raise ValueError("confidence必须是数字")
            
            if not isinstance(result["reason"], str):
                raise ValueError("reason必须是字符串")
            
            # 确保confidence在0-1范围内
            result["confidence"] = max(0.0, min(1.0, float(result["confidence"])))
            
            return result
            
        except json.JSONDecodeError as e:
            print(f"❌ JSON解析失败: {e}")
            print(f"响应内容: {response}")
            return {
                "question_index": -1,
                "confidence": 0.0,
                "reason": f"JSON解析失败: {e}"
            }
        except Exception as e:
            print(f"❌ 响应解析失败: {e}")
            return {
                "question_index": -1,
                "confidence": 0.0,
                "reason": f"响应解析失败: {e}"
            }
    
    def _parse_llm_response_for_knowledge(self, response: str) -> Dict[str, Any]:
        """
        解析LLM响应（知识点版本）
        
        Args:
            response: LLM API响应
            
        Returns:
            Dict: 解析后的结果
        """
        try:
            # 清理响应文本，提取JSON部分
            response = response.strip()
            if response.startswith("```json"):
                response = response[7:]
            if response.endswith("```"):
                response = response[:-3]
            response = response.strip()
            
            # 解析JSON
            result = json.loads(response)
            
            # 验证必要字段
            required_fields = ["question_index", "confidence", "reason"]
            for field in required_fields:
                if field not in result:
                    raise ValueError(f"缺少必要字段: {field}")
            
            # 验证数据类型
            if not isinstance(result["question_index"], int):
                raise ValueError("question_index必须是整数")
            
            if not isinstance(result["confidence"], (int, float)):
                raise ValueError("confidence必须是数字")
            
            if not isinstance(result["reason"], str):
                raise ValueError("reason必须是字符串")
            
            # 确保confidence在0-1范围内
            result["confidence"] = max(0.0, min(1.0, float(result["confidence"])))
            
            # 将question_index重命名为knowledge_index
            result["knowledge_index"] = result.pop("question_index")
            
            return result
            
        except json.JSONDecodeError as e:
            print(f"❌ JSON解析失败: {e}")
            print(f"响应内容: {response}")
            return {
                "knowledge_index": -1,
                "confidence": 0.0,
                "reason": f"JSON解析失败: {e}"
            }
        except Exception as e:
            print(f"❌ 响应解析失败: {e}")
            return {
                "knowledge_index": -1,
                "confidence": 0.0,
                "reason": f"响应解析失败: {e}"
            }
    
