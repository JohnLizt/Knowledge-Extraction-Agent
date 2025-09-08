"""
模型提取器模块
基于布局检测和OCR的PDF数据提取器
"""

from __future__ import annotations

import json
import os
import base64
import io
from pathlib import Path
from typing import Optional, Dict, Any, List
import fitz  # PyMuPDF
from PIL import Image
import numpy as np

from geekaca.extractors.base import Extractor
from geekaca.extractors.layout_detector import LayoutDetector
from geekaca.extractors.ocr import OCRProcessor
from geekaca.schemas.extract_data_schema import ExtractData, SourceRef, Page, Box


class ModelExtractor(Extractor):
    """基于模型的PDF数据提取器"""
    
    def __init__(self, 
                 output_dir: Optional[str] = None,
                 layout_model_name: str = "PP-DocLayout_plus-L",
                 enable_furigana_filter: bool = True,
                 **kwargs):
        """
        初始化模型提取器
        
        Args:
            output_dir: 输出目录路径
            layout_model_name: 布局检测模型名称
            enable_furigana_filter: 是否启用振假名过滤，默认为True
            **kwargs: 其他配置参数
        """
        self.output_dir = Path(output_dir) if output_dir else Path("data/outputs/model_extraction")
        self.layout_model_name = layout_model_name
        self.enable_furigana_filter = enable_furigana_filter
        self.config = kwargs
        
        # 确保输出目录存在
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建子目录
        (self.output_dir / "extractor_output").mkdir(parents=True, exist_ok=True)
        
        # 初始化组件
        self.layout_detector = LayoutDetector(model_name=layout_model_name)
        self.ocr_processor = OCRProcessor()
    
    def extract(self, pdf_path: str, **kwargs) -> Optional[ExtractData]:
        """
        提取PDF数据
        
        Args:
            pdf_path: PDF文件路径
            **kwargs: 其他提取参数
            
        Returns:
            ExtractData: 提取的数据对象，如果失败则返回None
        """
        try:
            # 验证文件路径
            pdf_file = Path(pdf_path)
            if not pdf_file.exists():
                print(f"❌ PDF文件不存在: {pdf_path}")
                return None
            
            print(f"🚀 开始提取PDF: {pdf_file.name}")
            
            # 1. 调用布局检测器
            print("📐 执行布局检测...")
            layout_result = self.layout_detector.detect_pdf_layout(
                str(pdf_file), 
                str(self.output_dir / "layout_detection")
            )
            
            if not layout_result:
                print("❌ 布局检测失败")
                return None
            
            print(f"✅ 布局检测完成，检测到 {layout_result['total_results']} 页")
            
            # 2. 分页OCR
            pages = []
            pdf_doc = fitz.open(str(pdf_file))
            print(f"📐 执行分页OCR...")
            
            try:
                for i, page_result in enumerate(layout_result['results']):
                    print(f"📄 处理第 {i+1} 页...")
                    
                    # 将PDF页面转换为图像
                    page_image_path = self._pdf_page_to_image(
                        pdf_doc, i, self.output_dir / "page_images"
                    )
                    
                    if not page_image_path:
                        print(f"⚠️ 第 {i+1} 页转换为图像失败")
                        continue
                    
                    # 调用OCR的process_image方法获取详细结果
                    ocr_results = self.ocr_processor.process_image(str(page_image_path), str(self.output_dir / "ocr"))
                    
                    if not ocr_results:
                        print(f"⚠️ 第 {i+1} 页OCR识别失败")
                        continue
                    
                    # 读取布局检测结果
                    layout_json_path = page_result['json_file']
                    page_boxes = self._load_layout_boxes(layout_json_path)
                    
                    # 过滤掉header和footer类型的box
                    filtered_boxes = self._filter_boxes(page_boxes)
                    
                    # 对重叠的box进行去重
                    deduplicated_boxes = self._deduplicate_boxes(filtered_boxes)
                    
                    # 为每个box填充OCR文本内容和切图
                    filled_boxes = self._fill_box_content(deduplicated_boxes, ocr_results, page_image_path)
                    
                    # 对boxes进行排序
                    sorted_boxes = self._sort_boxes(filled_boxes)
                    
                    # 创建页面对象
                    page = Page(
                        index=i + 1,
                        boxes=sorted_boxes
                    )
                    pages.append(page)
                    
                    print(f"✅ 第 {i+1} 页处理完成，包含 {len(filtered_boxes)} 个box")
            
            finally:
                pdf_doc.close()
            
            # 3. 创建提取数据对象
            source_ref = SourceRef(file=pdf_file.name)
            extract_data = ExtractData(
                source=source_ref,
                pages=pages,
                extracted_at=self._get_current_timestamp()
            )
            
            # 4. 输出JSON文件
            json_output_path = self.output_dir / "extractor_output" / f"{pdf_file.stem}_extract_data.json"
            self._save_extract_data_json(extract_data, str(json_output_path))

            # 5. 输出txt报告
            # txt_output_path = self.output_dir / "extractor_output" / f"{pdf_file.stem}_extract_data.txt"
            # self._save_extract_data_txt(extract_data, str(txt_output_path))
            
            print(f"🎉 PDF提取完成！")
            print(f"   - 处理页面数: {len(pages)}")
            print(f"   - 输出JSON: {json_output_path}")
            
            return extract_data
            
        except Exception as e:
            print(f"❌ PDF提取失败: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _pdf_page_to_image(self, pdf_doc: fitz.Document, page_index: int, 
                          output_dir: Path) -> Optional[Path]:
        """
        将PDF页面转换为图像
        
        Args:
            pdf_doc: PDF文档对象
            page_index: 页面索引
            output_dir: 输出目录
            
        Returns:
            Path: 图像文件路径，如果失败则返回None
        """
        try:
            if page_index >= len(pdf_doc):
                print(f"⚠️ 页面索引 {page_index} 超出范围")
                return None
            
            page = pdf_doc[page_index]
            
            # 设置渲染参数
            matrix = fitz.Matrix(2, 2)  # 2倍缩放，提高图像质量
            pix = page.get_pixmap(matrix=matrix)
            
            # 生成图像文件名
            image_filename = f"page_{page_index + 1:03d}.png"
            image_path = output_dir / image_filename
            
            # 保存图像
            output_dir.mkdir(parents=True, exist_ok=True)
            pix.save(str(image_path))
            pix = None
            
            return image_path
            
        except Exception as e:
            print(f"❌ PDF页面转图像失败: {e}")
            return None
    
    def _load_layout_boxes(self, layout_json_path: str) -> List[Box]:
        """
        加载布局检测的边界框数据
        
        Args:
            layout_json_path: 布局检测JSON文件路径
            
        Returns:
            List[Box]: 边界框列表
        """
        try:
            with open(layout_json_path, 'r', encoding='utf-8') as f:
                layout_data = json.load(f)
            
            boxes = []
            for box_data in layout_data.get('boxes', []):
                box = Box(
                    cls_id=box_data['cls_id'],
                    label=box_data['label'],
                    score=box_data['score'],
                    coordinate=box_data['coordinate'],
                    text=None,  # 初始为空，后续填充OCR文本
                    image_data=None  # 图像数据先置空
                )
                boxes.append(box)
            
            return boxes
            
        except Exception as e:
            print(f"❌ 加载布局检测结果失败: {e}")
            return []
    
    def _fill_box_content(self, boxes: List[Box], ocr_results: List[Dict[str, Any]], page_image_path: str) -> List[Box]:
        """
        为每个box精确填充OCR文本内容和切图
        
        Args:
            boxes: 布局检测的边界框列表
            ocr_results: OCR识别结果列表
            page_image_path: 页面图像文件路径
            
        Returns:
            List[Box]: 填充文本和图像后的边界框列表
        """
        filled_boxes = []
        
        for box in boxes:
            # 获取box的边界框坐标
            box_coords = box.coordinate  # [x0, y0, x1, y1]
            box_ocr_items = []
            
            # 收集该box内的所有OCR结果
            for ocr_result in ocr_results:
                if 'poly' in ocr_result and 'text' in ocr_result:
                    # 获取OCR文本的边界框
                    ocr_poly = ocr_result['poly']
                    ocr_text = ocr_result['text']
                    
                    # 计算OCR文本的边界框
                    ocr_bbox = self._poly_to_bbox(ocr_poly)
                    if ocr_bbox:
                        # 检查OCR文本是否在box内部
                        if self._is_overlapping(box_coords, ocr_bbox):
                            # 计算OCR框的高度
                            ocr_height = ocr_bbox[3] - ocr_bbox[1]
                            box_ocr_items.append({
                                'text': ocr_text,
                                'bbox': ocr_bbox,
                                'height': ocr_height
                            })
            
            # 根据配置决定是否过滤振假名
            if self.enable_furigana_filter:
                filtered_texts = self._filter_furigana_in_box(box_ocr_items)
            else:
                filtered_texts = [item['text'] for item in box_ocr_items]
            
            # 合并文本
            box.text = ' '.join(filtered_texts)
            
            # 如果是图像类型的box，进行切图
            if box.label == "image":
                box.image_data = self._crop_image_from_box(page_image_path, box_coords)
            
            filled_boxes.append(box)
        
        return filled_boxes
    
    def _filter_boxes(self, boxes: List[Box]) -> List[Box]:
        """
        过滤掉label为'header'和'footer'的box
        
        Args:
            boxes: 边界框列表
            
        Returns:
            List[Box]: 过滤后的边界框列表
        """
        filtered_boxes = []
        excluded_labels = {'header', 'footer', 'doc_title', 'number'}
        
        for box in boxes:
            if box.label not in excluded_labels:
                filtered_boxes.append(box)
            else:
                print(f"🔍 过滤掉 {box.label} 类型的box")
        
        return filtered_boxes
    
    def _sort_boxes(self, boxes: List[Box], threshold: int = 30) -> List[Box]:
        """
        对boxes进行排序：先按y0升序，再按x0升序排序
        
        Args:
            boxes: 边界框列表
            
        Returns:
            List[Box]: 排序后的边界框列表
        """
        if not boxes:
            return boxes
        
        # 首先按y0升序排序
        boxes_with_y0 = [(box, box.coordinate[1]) for box in boxes]  # (box, y0)
        boxes_with_y0.sort(key=lambda x: x[1])  # 按y0排序
        
        sorted_boxes = []
        current_row = []
        current_y0 = None
        
        for box, y0 in boxes_with_y0:
            if current_y0 is None or abs(y0 - current_y0) <= threshold:
                # 同一行
                current_row.append(box)
                current_y0 = y0
            else:
                # 新的一行，先对当前行按x0排序
                current_row.sort(key=lambda b: b.coordinate[0])  # 按x0排序
                sorted_boxes.extend(current_row)
                
                # 开始新行
                current_row = [box]
                current_y0 = y0
        
        # 处理最后一行
        if current_row:
            current_row.sort(key=lambda b: b.coordinate[0])  # 按x0排序
            sorted_boxes.extend(current_row)
        
        return sorted_boxes
    
    def _filter_furigana_in_box(self, box_ocr_items: List[Dict], threshold: float = 0.8) -> List[str]:
        """
        在单个box内过滤振假名
        
        Args:
            box_ocr_items: box内的OCR项目列表，每个项目包含text, bbox, height
            
        Returns:
            List[str]: 过滤后的文本列表
        """
        if not box_ocr_items:
            return []
        
        # 计算高度阈值（box内OCR框的最大高度）
        heights = [item['height'] for item in box_ocr_items]
        max_height = max(heights) if heights else 0
        
        # 设置高度阈值：小于最大高度的threshold倍
        height_threshold = max_height * threshold
        
        filtered_texts = []
        
        for item in box_ocr_items:
            text = item['text']
            height = item['height']
            
            # 检查是否为振假名
            is_furigana = False
            
            # 过滤条件1：OCR边界框高度显著小于正文
            if height < height_threshold:
                # 过滤条件2：全部为平假名（不含其他符号）
                if self._is_all_hiragana(text):
                     is_furigana = True
            
            # 如果不是振假名，则保留
            if not is_furigana:
                filtered_texts.append(text)
        
        return filtered_texts
    
    def _is_all_hiragana(self, text: str) -> bool:
        """
        检查文本是否全部为平假名
        
        Args:
            text: 待检查的文本
            
        Returns:
            bool: 是否全部为平假名
        """
        if not text or not text.strip():
            return False
        
        text = text.strip()
        
        # 平假名范围: ひらがな (U+3040-U+309F)
        for char in text:
            if not ('\u3040' <= char <= '\u309F'):
                return False
        
        return True
    
    def _crop_image_from_box(self, page_image_path: str, box_coords: List[float]) -> Optional[str]:
        """
        从页面图像中切出指定box区域的图像，并转换为base64编码
        
        Args:
            page_image_path: 页面图像文件路径
            box_coords: 边界框坐标 [x0, y0, x1, y1]
            
        Returns:
            str: base64编码的图像数据，如果失败则返回None
        """
        try:
            # 检查图像文件是否存在
            if not Path(page_image_path).exists():
                print(f"⚠️ 页面图像文件不存在: {page_image_path}")
                return None
            
            # 打开页面图像
            with Image.open(page_image_path) as img:
                # 获取图像尺寸
                img_width, img_height = img.size
                
                # 提取box坐标
                x0, y0, x1, y1 = box_coords
                
                # 确保坐标在图像范围内
                x0 = max(0, int(x0))
                y0 = max(0, int(y0))
                x1 = min(img_width, int(x1))
                y1 = min(img_height, int(y1))
                
                # 检查box是否有效
                if x0 >= x1 or y0 >= y1:
                    print(f"⚠️ 无效的box坐标: [{x0}, {y0}, {x1}, {y1}]")
                    return None
                
                # 切图
                cropped_img = img.crop((x0, y0, x1, y1))
                
                # 转换为base64编码
                buffer = io.BytesIO()
                cropped_img.save(buffer, format='PNG')
                img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
                
                return img_base64
                
        except Exception as e:
            print(f"⚠️ 切图失败: {e}")
            return None
    
    def _poly_to_bbox(self, poly: List[List[float]]) -> Optional[List[float]]:
        """
        将多边形坐标转换为边界框坐标
        
        Args:
            poly: 多边形坐标列表 [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            
        Returns:
            List[float]: 边界框坐标 [x0, y0, x1, y1]，如果失败则返回None
        """
        try:
            if not poly or len(poly) < 4:
                return None
            
            # 提取所有x和y坐标
            x_coords = [point[0] for point in poly]
            y_coords = [point[1] for point in poly]
            
            # 计算边界框
            x0 = min(x_coords)
            y0 = min(y_coords)
            x1 = max(x_coords)
            y1 = max(y_coords)
            
            return [x0, y0, x1, y1]
            
        except Exception as e:
            print(f"⚠️ 多边形转边界框失败: {e}")
            return None
    
    def _is_overlapping(self, bbox1: List[float], bbox2: List[float], threshold: float = 0.7) -> bool:
        """
        检查两个边界框是否重叠
        
        Args:
            bbox1: 第一个边界框 [x0, y0, x1, y1]
            bbox2: 第二个边界框 [x0, y0, x1, y1]
            threshold: 重叠阈值
            
        Returns:
            bool: 是否重叠
        """
        try:
            x1_0, y1_0, x1_1, y1_1 = bbox1
            x2_0, y2_0, x2_1, y2_1 = bbox2
            
            # 计算重叠区域
            overlap_x0 = max(x1_0, x2_0)
            overlap_y0 = max(y1_0, y2_0)
            overlap_x1 = min(x1_1, x2_1)
            overlap_y1 = min(y1_1, y2_1)
            
            # 检查是否有重叠
            if overlap_x0 < overlap_x1 and overlap_y0 < overlap_y1:
                # 计算重叠面积
                overlap_area = (overlap_x1 - overlap_x0) * (overlap_y1 - overlap_y0)
                
                # 计算两个框的面积
                area1 = (x1_1 - x1_0) * (y1_1 - y1_0)
                area2 = (x2_1 - x2_0) * (y2_1 - y2_0)
                
                # 计算重叠比例
                overlap_ratio = overlap_area / min(area1, area2)
                
                return overlap_ratio >= threshold
            
            return False
            
        except Exception as e:
            print(f"⚠️ 重叠检查失败: {e}")
            return False
    
    def _calculate_overlap_ratio(self, bbox1: List[float], bbox2: List[float]) -> float:
        """
        计算两个边界框的重叠比例
        
        Args:
            bbox1: 第一个边界框 [x0, y0, x1, y1]
            bbox2: 第二个边界框 [x0, y0, x1, y1]
            
        Returns:
            float: 重叠比例
        """
        try:
            x1_0, y1_0, x1_1, y1_1 = bbox1
            x2_0, y2_0, x2_1, y2_1 = bbox2
            
            # 计算重叠区域
            overlap_x0 = max(x1_0, x2_0)
            overlap_y0 = max(y1_0, y2_0)
            overlap_x1 = min(x1_1, x2_1)
            overlap_y1 = min(y1_1, y2_1)
            
            # 检查是否有重叠
            if overlap_x0 < overlap_x1 and overlap_y0 < overlap_y1:
                # 计算重叠面积
                overlap_area = (overlap_x1 - overlap_x0) * (overlap_y1 - overlap_y0)
                
                # 计算两个框的面积
                area1 = (x1_1 - x1_0) * (y1_1 - y1_0)
                area2 = (x2_1 - x2_0) * (y2_1 - y2_0)
                
                # 计算重叠比例（相对于较小的框）
                return overlap_area / min(area1, area2)
            
            return 0.0
            
        except Exception as e:
            print(f"⚠️ 重叠比例计算失败: {e}")
            return 0.0
    
    def _deduplicate_boxes(self, boxes: List[Box], overlap_threshold: float = 0.8) -> List[Box]:
        """
        对重叠的box进行去重，保留较大的box
        
        Args:
            boxes: box列表
            overlap_threshold: 重叠阈值，默认0.7
            
        Returns:
            List[Box]: 去重后的box列表
        """
        try:
            if not boxes or len(boxes) <= 1:
                return boxes
            
            # 计算每个box的面积
            boxes_with_area = []
            for box in boxes:
                coords = box.coordinate
                if len(coords) >= 4:
                    area = (coords[2] - coords[0]) * (coords[3] - coords[1])
                    boxes_with_area.append((box, area))
                else:
                    # 如果坐标不完整，跳过该box
                    print(f"⚠️ 跳过坐标不完整的box: {coords}")
                    continue
            
            if not boxes_with_area:
                return boxes
            
            # 按面积降序排序，面积大的优先保留
            boxes_with_area.sort(key=lambda x: x[1], reverse=True)
            
            # 去重逻辑
            deduplicated_boxes = []
            for i, (box1, area1) in enumerate(boxes_with_area):
                is_duplicate = False
                
                # 检查是否与已保留的box重叠
                for j, (box2, area2) in enumerate(boxes_with_area[:i]):
                    if self._is_overlapping(box1.coordinate, box2.coordinate, overlap_threshold):
                        is_duplicate = True
                        # print(f"🔍 发现重叠box: {box1.label}(面积:{area1:.0f}) 与 {box2.label}(面积:{area2:.0f})")
                        break
                
                if not is_duplicate:
                    deduplicated_boxes.append(box1)

            if len(boxes) != len(deduplicated_boxes):
                print(f"📦 box去重: {len(boxes)} -> {len(deduplicated_boxes)} (移除 {len(boxes) - len(deduplicated_boxes)} 个重叠box)")

            return deduplicated_boxes
            
        except Exception as e:
            print(f"❌ box去重失败: {e}")
            return boxes
    
    def _save_extract_data_json(self, extract_data: ExtractData, output_path: str):
        """
        保存提取数据为JSON文件
        
        Args:
            extract_data: 提取的数据对象
            output_path: 输出文件路径
        """
        try:
            # 转换为字典
            data_dict = extract_data.model_dump()
            
            # 确保输出目录存在
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            
            # 保存JSON文件
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data_dict, f, ensure_ascii=False, indent=2)
            
            print(f"✅ 提取数据已保存到: {output_path}")
            
        except Exception as e:
            print(f"❌ 保存JSON文件失败: {e}")
    
    def _save_extract_data_txt(self, extract_data: ExtractData, output_path: str):
        """
        保存提取数据为txt文件
        
        Args:
            extract_data: 提取的数据对象
            output_path: 输出文件路径
        """
        try:
            # 转换为字典
            data_dict = extract_data.model_dump()
            
            # 确保输出目录存在
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
            report_lines = []
            report_lines.append("=" * 80)
            report_lines.append("日语学习文档文本提取报告")
            report_lines.append("=" * 80)
            report_lines.append(f"源文件: {data_dict['source']['file']}")
            report_lines.append(f"提取时间: {data_dict['extracted_at']}")
            report_lines.append(f"总页数: {len(data_dict['pages'])}")
            report_lines.append("=" * 80)
            report_lines.append("")
            
            # 遍历每一页
            for page in data_dict['pages']:
                page_index = page['index']
                report_lines.append(f"第 {page_index} 页")
                report_lines.append("-" * 40)
                
                # 收集该页所有text类型的box
                text_boxes = []
                for box in page['boxes']:
                    if box.get('text', '').strip():
                        text_boxes.append(box['text'].strip())
                
                if text_boxes:
                    # 用换行符连接所有文本
                    page_text = '\n'.join(text_boxes)
                    report_lines.append(page_text)
                else:
                    report_lines.append("(该页无文本内容)")
                
                report_lines.append("")
                report_lines.append("")
            
            report_content = '\n'.join(report_lines)
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report_content)
            print(f"✅ txt报告已保存到: {output_path}")
        except Exception as e:
            print(f"❌ 保存txt文件失败: {e}")


    def _get_current_timestamp(self) -> str:
        """获取当前时间戳"""
        from datetime import datetime
        return datetime.now().isoformat()
    
    def cleanup(self):
        """清理资源"""
        # 清理OCR处理器
        if hasattr(self.ocr_processor, 'cleanup'):
            self.ocr_processor.cleanup()
        
        # 清理布局检测器
        if hasattr(self.layout_detector, 'cleanup'):
            self.layout_detector.cleanup()
    
    def __enter__(self):
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.cleanup()