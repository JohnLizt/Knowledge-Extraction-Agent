from __future__ import annotations

import json
import os
from datetime import datetime
import re
import time
from typing import List, Optional
from pathlib import Path

from geekaca.agents.question.question_agent import QuestionAgent
from geekaca.extractors.model_extractor import ModelExtractor
from geekaca.llm.aliyun_provider import AliyunProvider
from geekaca.schemas.knowledge_schema import KnowledgePoint, SourceRef, Image
from geekaca.llm import LLMProvider, OpenAIProvider
from geekaca.utils.utils import load_extract_data_from_json


class KnowledgeAgent(QuestionAgent):
    """Agent responsible for extracting knowledge points from documents using ModelExtractor and ChatGPT API."""

    def __init__(self, llm_provider: Optional[LLMProvider] = None, image_support: bool = False, batch_size: int = 1):
        """
        初始化KnowledgeAgent
        
        Args:
            llm_provider: LLM提供商实例，如果为None则使用默认的OpenAI提供商
            image_support: 是否支持图像输入
            batch_size: 批量处理页面数量，默认为1（逐页处理）
        """
        # 调用父类构造函数
        super().__init__(llm_provider, image_support, batch_size)
        
        # 加载知识点提取的提示词模板
        self.prompt_template = self._load_knowledge_prompt_template()

    def _load_knowledge_prompt_template(self) -> str:
        """
        加载知识点提取的提示词模板文件
        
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
                raise FileNotFoundError(f"知识点提示词文件不存在: {prompt_file}")
        except Exception as e:
            print(f"⚠️ 加载知识点提示词文件失败: {e}")
            # 如果加载失败，返回一个简单的默认模板
            return """请从以下文档内容中抽取知识点信息，并返回JSON格式数据：

每个知识点包含以下字段：
1. **title**: string类型；表示知识点的标题；必须是中文
2. **content**: string类型；表示知识点的详细内容；必须是中文

请返回JSON数组格式。

## 输入内容
{page_content}"""

    def extract_knowledge(self, source_path: str) -> List[KnowledgePoint]:
        """Extract knowledge points from the given document path.

        Args:
            source_path: Path to the input document.

        Returns:
            A list of KnowledgePoint objects.
        """
        try:
            # 1. 检查是否已有提取结果
            extract_dir = Path("data/outputs") / Path(source_path).stem
            json_dir = extract_dir / "extractor_output"
            
            # 查找JSON结果文件
            json_files = list(json_dir.glob("*.json")) if json_dir.exists() else []
            
            if json_files:
                print(f"🔍 发现已有提取结果: {len(json_files)} 个JSON文件")
                # 从JSON文件加载数据
                extract_data = load_extract_data_from_json(json_files[0])
            else:
                print(f"🔍 开始处理文档: {source_path}")
                # 使用ModelExtractor处理文档
                extractor = ModelExtractor(output_dir=str(extract_dir))
                extract_data = extractor.extract(source_path)
            
            if not extract_data or not extract_data.pages:
                print("⚠️ 文档处理失败或没有页面数据")
                return []
            
            print(f"✅ 文档处理完成，共 {len(extract_data.pages)} 页")
            
            # 2. 批量调用LLM API提取知识点
            print(f"🤖 调用LLM API提取知识点 (批量大小: {self.batch_size})...")
            all_knowledge_points = []
            llm_inputs = []
            
            # 按批量大小分组处理页面
            for batch_start in range(0, len(extract_data.pages), self.batch_size):
                batch_end = min(batch_start + self.batch_size, len(extract_data.pages))
                batch_pages = extract_data.pages[batch_start:batch_end]
                
                print(f" 处理批次 {batch_start//self.batch_size + 1}: 页面 {batch_start + 1}-{batch_end} ({len(batch_pages)} 页)...")
                
                # 准备批量数据
                batch_input, batch_images_data = self._prepare_batch_llm_input(batch_pages, extract_data.source)
                llm_inputs.append(batch_input)

                # 调用LLM API
                knowledge_data = self._call_llm_api(batch_input)
                
                # 解析响应
                batch_knowledge_points = self._parse_batch_llm_response_for_knowledge(knowledge_data, extract_data.source, batch_pages)
                
                if self.image_support:
                    # 处理批量图像相关性
                    self._process_batch_images_for_knowledge(batch_images_data, batch_knowledge_points)

                print(f"✅ 批次 {batch_start//self.batch_size + 1} 提取到 {len(batch_knowledge_points)} 个知识点")
                all_knowledge_points.extend(batch_knowledge_points)

            self._save_llm_inputs(llm_inputs, source_path)    
            print(f"✅ 成功提取 {len(all_knowledge_points)} 个知识点")
            return all_knowledge_points
            
        except Exception as e:
            print(f"❌ 知识点提取失败: {e}")
            import traceback
            traceback.print_exc()
            return []

    def _parse_llm_response_for_page(self, response: str, source_ref, page_index: int) -> List[KnowledgePoint]:
        """解析LLM响应并转换为KnowledgePoint对象"""
        try:
            # 清理响应文本，提取JSON部分
            response_clean = response.strip()
            if response_clean.startswith("```json"):
                response_clean = response_clean[7:]
            if response_clean.endswith("```"):
                response_clean = response_clean[:-3]
            response_clean = response_clean.strip()
            
            # 解析JSON
            parsed_data = json.loads(response_clean)
            
            # 处理不同的返回格式
            if isinstance(parsed_data, dict):
                # 如果是字典格式，尝试提取data字段
                if "data" in parsed_data:
                    knowledge_data = parsed_data["data"]
                elif "knowledge_points" in parsed_data:
                    knowledge_data = parsed_data["knowledge_points"]
                elif "results" in parsed_data:
                    knowledge_data = parsed_data["results"]
                else:
                    # 如果字典中没有预期的字段，尝试直接使用
                    knowledge_data = parsed_data
            elif isinstance(parsed_data, list):
                # 如果直接是数组格式
                knowledge_data = parsed_data
            else:
                raise ValueError(f"无法识别的响应格式: {type(parsed_data)}")
            
            # 确保knowledge_data是列表
            if not isinstance(knowledge_data, list):
                raise ValueError(f"知识点数据不是列表格式: {type(knowledge_data)}")
            
            # 转换为KnowledgePoint对象
            knowledge_points = []
            current_time = datetime.now().isoformat()
            
            for i, k_data in enumerate(knowledge_data):
                if not isinstance(k_data, dict):
                    print(f"⚠️ 跳过非字典格式的知识点数据: {k_data}")
                    continue
                
                # 生成知识点ID，包含页码信息
                knowledge_id = f"p{page_index}_k{i+1}"
                
                knowledge_point = KnowledgePoint(
                    id=knowledge_id,
                    title=k_data.get("title", ""),
                    content=k_data.get("content", ""),
                    source=SourceRef(file=source_ref.file, page=page_index),
                    extracted_at=current_time,
                )
                knowledge_points.append(knowledge_point)
            
            return knowledge_points
            
        except json.JSONDecodeError as e:
            print(f"❌ 第 {page_index} 页JSON解析失败: {e}")
            print(f"响应内容: {response}")
            return []
        except Exception as e:
            print(f"❌ 第 {page_index} 页响应解析失败: {e}")
            print(f"响应内容: {response}")
            return []

    def _parse_batch_llm_response_for_knowledge(self, response: str, source_ref, pages) -> List[KnowledgePoint]:
        """解析批量LLM响应并转换为KnowledgePoint对象"""
        try:
            # 清理响应文本，提取JSON部分
            response_clean = response.strip()
            if response_clean.startswith("```json"):
                response_clean = response_clean[7:]
            if response_clean.endswith("```"):
                response_clean = response_clean[:-3]
            response_clean = response_clean.strip()
            
            # 解析JSON
            parsed_data = json.loads(response_clean)
            
            # 处理不同的返回格式
            if isinstance(parsed_data, dict):
                # 如果是字典格式，尝试提取data字段
                if "data" in parsed_data:
                    knowledge_data = parsed_data["data"]
                elif "knowledge_points" in parsed_data:
                    knowledge_data = parsed_data["knowledge_points"]
                elif "results" in parsed_data:
                    knowledge_data = parsed_data["results"]
                else:
                    # 如果字典中没有预期的字段，尝试直接使用
                    knowledge_data = parsed_data
            elif isinstance(parsed_data, list):
                # 如果直接是数组格式
                knowledge_data = parsed_data
            else:
                raise ValueError(f"无法识别的响应格式: {type(parsed_data)}")
            
            # 确保knowledge_data是列表
            if not isinstance(knowledge_data, list):
                raise ValueError(f"知识点数据不是列表格式: {type(knowledge_data)}")
            
            # 转换为KnowledgePoint对象
            knowledge_points = []
            current_time = datetime.now().isoformat()
            
            for i, k_data in enumerate(knowledge_data):
                if not isinstance(k_data, dict):
                    print(f"⚠️ 跳过非字典格式的知识点数据: {k_data}")
                    continue
                
                # 生成知识点ID，包含页码信息
                # 对于批量处理，我们需要根据知识点在响应中的位置来推断页码
                page_index = self._infer_page_index(i, len(knowledge_data), pages)
                knowledge_id = f"p{page_index}_k{i+1}"
                
                knowledge_point = KnowledgePoint(
                    id=knowledge_id,
                    title=k_data.get("title", ""),
                    content=k_data.get("content", ""),
                    source=SourceRef(file=source_ref.file, page=page_index),
                    extracted_at=current_time,
                )
                knowledge_points.append(knowledge_point)
            
            return knowledge_points
            
        except json.JSONDecodeError as e:
            print(f"❌ 批量JSON解析失败: {e}")
            print(f"响应内容: {response}")
            return []
        except Exception as e:
            print(f"❌ 批量响应解析失败: {e}")
            print(f"响应内容: {response}")
            return []

    def _process_batch_images_for_knowledge(self, images_data: List[dict], knowledge_points: List[KnowledgePoint]):
        """
        处理批量图像相关性（知识点版本）
        
        Args:
            images_data: 图像数据列表
            knowledge_points: 知识点列表
        """
        if not images_data or not knowledge_points:
            return
            
        print(f"🔍 开始提取图像，共 {len(images_data)} 张图像")
        for image_data in images_data:
            match_result = self.image_agent.judge_image_knowledge_correlation(image_data, knowledge_points)
            if match_result["knowledge_index"] != -1:
                matched_knowledge = knowledge_points[match_result["knowledge_index"]]
                if matched_knowledge.images is None:
                    matched_knowledge.images = []
                matched_knowledge.images.append(Image(
                    data=image_data,
                    confidence=match_result["confidence"],
                    reason=match_result["reason"]
                ))
                print(f"✅ {matched_knowledge.id} 知识点提取到图片")


