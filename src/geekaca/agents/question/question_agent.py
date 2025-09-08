from __future__ import annotations

import json
import os
from datetime import datetime
import re
import time
from typing import List, Optional
from pathlib import Path

from geekaca.agents.image.image_agent import ImageAgent
from geekaca.extractors.model_extractor import ModelExtractor
from geekaca.llm.aliyun_provider import AliyunProvider
from geekaca.schemas.question_schema import Image, Question, SourceRef
from geekaca.llm import LLMProvider, OpenAIProvider
from geekaca.utils.utils import load_extract_data_from_json


class QuestionAgent:
    """Agent responsible for extracting questions from documents using ModelExtractor and ChatGPT API."""

    def __init__(self, llm_provider: Optional[LLMProvider] = None, image_support: bool = False, batch_size: int = 1):
        """
        初始化QuestionAgent
        
        Args:
            llm_provider: LLM提供商实例，如果为None则使用默认的OpenAI提供商
            image_support: 是否支持图像输入
            batch_size: 批量处理页面数量，默认为1（逐页处理）
        """
        
        # 设置LLM提供商
        if llm_provider:
            self.llm_provider = llm_provider
        else:
            # 使用默认的OpenAI提供商
            self.llm_provider = OpenAIProvider(model="gpt-4o")
        
        # 设置是否支持图像输入
        self.image_support = image_support
        self.image_agent = None
        if self.image_support:
            self.image_agent = ImageAgent(AliyunProvider(model="qwen-vl-plus"))
        
        # 设置批量大小
        self.batch_size = max(1, batch_size)  # 确保至少为1
        self.max_retries = 10
        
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
    

    def extract_questions(self, source_path: str) -> List[Question]:
        """Extract questions from the given document path.

        Args:
            source_path: Path to the input document.

        Returns:
            A list of Question objects.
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
            
            # 2. 批量调用LLM API提取题目
            print(f"🤖 调用LLM API提取题目 (批量大小: {self.batch_size} 页)...")
            all_questions = []
            llm_inputs = []
            
            # 按批量大小分组处理页面
            for batch_start in range(0, len(extract_data.pages), self.batch_size):
                
                # 重试机制
                for attempt in range(self.max_retries):
                    try:
                        batch_end = min(batch_start + self.batch_size, len(extract_data.pages))
                        batch_pages = extract_data.pages[batch_start:batch_end]
                        
                        print(f" 处理批次 {batch_start//self.batch_size + 1}: 页面 {batch_start + 1}-{batch_end} ({len(batch_pages)} 页)...")
                        
                        # 准备批量数据
                        batch_input, batch_images_data = self._prepare_batch_llm_input(batch_pages, extract_data.source)
                        llm_inputs.append(batch_input)

                        # 调用LLM API
                        questions_data = self._call_llm_api(batch_input)
                        
                        # 解析响应
                        batch_questions = self._parse_batch_llm_response(questions_data, extract_data.source, batch_pages)
                        
                        if self.image_support:
                            # 处理批量图像相关性
                            self._process_batch_images(batch_images_data, batch_questions)

                        print(f"✅ 批次 {batch_start//self.batch_size + 1} 提取到 {len(batch_questions)} 个题目")
                        all_questions.extend(batch_questions)
                        break
                
                    except Exception as e:
                        if attempt < self.max_retries - 1:
                            print(f"⚠️ batch {batch_start//self.batch_size + 1} 提取题目失败, (第 {attempt + 1} 次尝试): {e}")
                            time.sleep(1)
                            continue
                        else:
                            print(f"❌ batch {batch_start//self.batch_size + 1} 提取题目失败, (重试到达上限 {self.max_retries} 次): {e}")
                            raise

            self._save_llm_inputs(llm_inputs, source_path)    
            print(f"✅ 成功提取 {len(all_questions)} 个题目")
            return all_questions
            
        except Exception as e:
            print(f"❌ 题目提取失败: {e}")
            import traceback
            traceback.print_exc()
            return []


    def _save_llm_inputs(self, llm_inputs: List[str], source_path: str):
        """
        保存LLM输入
        """
        output_file = "data/outputs/" + source_path.stem + f"/results/{self.__class__.__name__}_llm_inputs.txt"
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, "w", encoding="utf-8") as f:
            for i, llm_input in enumerate(llm_inputs):
                f.write(f"第 {i * self.batch_size + 1} 页\n")
                f.write("=" * 80 + "\n")
                f.write(llm_input + "\n")
                f.write("=" * 80 + "\n")

                
    def _prepare_llm_input_for_page(self, page, source_ref) -> tuple[str, List[dict]]:
        """
        准备单页数据发送给LLM的输入
        
        Args:
            page: 单页数据
            source_ref: 源文件引用
            
        Returns:
            tuple: (格式化的输入文本, 图像数据列表)
        """
        # 构建页面内容
        page_content = ""
        images_data = []
        image_counter = 0
        
        for box_idx, box in enumerate(page.boxes):
            # page_content += f"\n[区域 {box_idx + 1}] 类型: {box.label}\n"
            # page_content += f"坐标: {box.coordinate}\n"

            if box.text:
                page_content += f"{box.text}\n"
            
            if box.label == "image" and box.image_data:
                # 使用LLM提供商格式化图像数据
                images_data.append(box.image_data)
                image_counter += 1
        
        # 使用提示词模板
        input_text = self.prompt_template.format(page_content=page_content)
        
        return input_text, images_data

    def _prepare_batch_llm_input(self, pages, source_ref) -> tuple[str, List[dict]]:
        """
        准备批量页面数据发送给LLM的输入
        
        Args:
            pages: 页面列表
            source_ref: 源文件引用
            
        Returns:
            tuple: (格式化的输入文本, 图像数据列表)
        """
        # 构建批量页面内容
        batch_content = ""
        all_images_data = []
        
        for page_idx, page in enumerate(pages):
            # batch_content += f"\n=== 第 {page.index} 页 ===\n"
            
            for box_idx, box in enumerate(page.boxes):
                if box.text:
                    batch_content += f"{box.text}\n"
                
                if box.label == "image" and box.image_data:
                    # 使用LLM提供商格式化图像数据
                    all_images_data.append(box.image_data)
        
        # 使用提示词模板
        input_text = self.prompt_template.format(page_content=batch_content)
        
        return input_text, all_images_data


    def _call_llm_api(self, input_text: str) -> str:
        """
        调用LLM API，支持重试机制
        
        Args:
            input_text: 输入文本
            
        Returns:
            str: API响应
        """
        try:
            # 使用LLM提供商构建消息
            messages = self.llm_provider.build_messages(input_text)
            
            # 调用API
            response = self.llm_provider.call_api(messages)
            return response
            
        except Exception as e:
            print(f"❌ LLM API调用失败: {e}")
            raise

    def _parse_llm_response_for_page(self, response: str, source_ref, page_index: int) -> List[Question]:
        """解析LLM响应并转换为Question对象"""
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
                    questions_data = parsed_data["data"]
                elif "questions" in parsed_data:
                    questions_data = parsed_data["questions"]
                elif "results" in parsed_data:
                    questions_data = parsed_data["results"]
                else:
                    # 如果字典中没有预期的字段，尝试直接使用
                    questions_data = parsed_data
            elif isinstance(parsed_data, list):
                # 如果直接是数组格式
                questions_data = parsed_data
            else:
                raise ValueError(f"无法识别的响应格式: {type(parsed_data)}")
            
            # 确保questions_data是列表
            if not isinstance(questions_data, list):
                raise ValueError(f"题目数据不是列表格式: {type(questions_data)}")
            
            # 转换为Question对象
            questions = []
            current_time = datetime.now().isoformat()
            
            for i, q_data in enumerate(questions_data):
                if not isinstance(q_data, dict):
                    print(f"⚠️ 跳过非字典格式的题目数据: {q_data}")
                    continue
                
                # 生成题目ID，包含页码信息
                question_id = f"p{page_index}_q{i+1}"
                
                question = Question(
                    id=question_id,
                    stem=q_data.get("stem", ""),
                    description=q_data.get("description"),
                    type=q_data.get("type"),
                    options=q_data.get("options"),
                    answer=q_data.get("answer"),
                    explanation=q_data.get("explanation"),
                    source=SourceRef(file=source_ref.file, page=page_index),
                    extracted_at=current_time,
                )
                questions.append(question)
            
            return questions
            
        except json.JSONDecodeError as e:
            print(f"❌ 第 {page_index} 页JSON解析失败: {e}")
            print(f"响应内容: {response}")
            return []
        except Exception as e:
            print(f"❌ 第 {page_index} 页响应解析失败: {e}")
            print(f"响应内容: {response}")
            return []

    def _parse_batch_llm_response(self, response: str, source_ref, pages) -> List[Question]:
        """解析批量LLM响应并转换为Question对象"""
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
                    questions_data = parsed_data["data"]
                elif "questions" in parsed_data:
                    questions_data = parsed_data["questions"]
                elif "results" in parsed_data:
                    questions_data = parsed_data["results"]
                else:
                    # 如果字典中没有预期的字段，尝试直接使用
                    questions_data = parsed_data
            elif isinstance(parsed_data, list):
                # 如果直接是数组格式
                questions_data = parsed_data
            else:
                raise ValueError(f"无法识别的响应格式: {type(parsed_data)}")
            
            # 确保questions_data是列表
            if not isinstance(questions_data, list):
                raise ValueError(f"题目数据不是列表格式: {type(questions_data)}")
            
            # 转换为Question对象
            questions = []
            current_time = datetime.now().isoformat()
            
            for i, q_data in enumerate(questions_data):
                if not isinstance(q_data, dict):
                    print(f"⚠️ 跳过非字典格式的题目数据: {q_data}")
                    continue
                
                # 生成题目ID，包含页码信息
                # 对于批量处理，我们需要根据题目在响应中的位置来推断页码
                page_index = self._infer_page_index(i, len(questions_data), pages)
                question_id = f"p{page_index}_q{i+1}"
                
                question = Question(
                    id=question_id,
                    stem=q_data.get("stem", ""),
                    description=q_data.get("description"),
                    type=q_data.get("type"),
                    sentences=q_data.get("sentences"),
                    options=q_data.get("options"),
                    answer=q_data.get("answer"),
                    explanation=q_data.get("explanation"),
                    source=SourceRef(file=source_ref.file, page=page_index),
                    extracted_at=current_time,
                )
                questions.append(question)
            
            return questions
            
        except Exception as e:
            print(f"❌ LLM响应解析失败: {e}")
            print(f"响应内容: {response}")
            raise

    def _infer_page_index(self, question_index: int, total_questions: int, pages) -> int:
        """
        根据题目索引推断页码
        
        Args:
            question_index: 题目在响应中的索引
            total_questions: 总题目数
            pages: 页面列表
            
        Returns:
            int: 推断的页码
        """
        if len(pages) == 1:
            return pages[0].index
        
        # 简单策略：按比例分配题目到页面
        questions_per_page = total_questions / len(pages)
        page_idx = int(question_index / questions_per_page)
        page_idx = min(page_idx, len(pages) - 1)  # 确保不超出范围
        
        return pages[page_idx].index

    def _process_batch_images(self, images_data: List[dict], questions: List[Question]):
        """
        处理批量图像相关性
        
        Args:
            images_data: 图像数据列表
            questions: 题目列表
        """
        if not images_data or not questions:
            return
            
        print(f"🔍 开始提取图像，共 {len(images_data)} 张图像")
        for image_data in images_data:
            match_result = self.image_agent.judge_image_question_correlation(image_data, questions)
            if match_result["question_index"] != -1:
                matched_question = questions[match_result["question_index"]]
                if matched_question.images is None:
                    matched_question.images = []
                matched_question.images.append(Image(
                    data=image_data,
                    confidence=match_result["confidence"],
                    reason=match_result["reason"]
                ))
                print(f"✅ {matched_question.id} 题目提取到图片")
