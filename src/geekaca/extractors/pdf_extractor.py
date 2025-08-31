from __future__ import annotations

import hashlib
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any

import fitz  # PyMuPDF

from geekaca.schemas.document_schema import (
    Document,
    Page,
    Block,
    TextLine,
    TextSpan,
    BoundingBox,
    DocSourceRef,
)


def _bbox_from_tuple(b: tuple) -> BoundingBox:
    x0, y0, x1, y1 = b
    return BoundingBox(x0=float(x0), y0=float(y0), x1=float(x1), y1=float(y1))


def _is_kana_only(text: str) -> bool:
    if not text:
        return False
    for ch in text:
        code = ord(ch)
        # Hiragana 3040–309F, Katakana 30A0–30FF, Halfwidth Katakana FF66–FF9D
        if not (
            0x3040 <= code <= 0x309F
            or 0x30A0 <= code <= 0x30FF
            or 0xFF66 <= code <= 0xFF9D
        ):
            # Allow punctuation and spaces commonly used in ruby
            if ch not in " ・･()（）[]【】〈〉《》、。．，.：:;/；/\\|" and not ch.isspace():
                return False
    return True


def _extract_pdf_to_document(path: str, extract_images: bool = True) -> Document:
    doc = fitz.open(path)
    pages: List[Page] = []
    
    # 创建图像存储目录
    temp_dir = Path("data/temp")
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    for page_index in range(len(doc)):
        page = doc[page_index]
        text_dict = page.get_text("dict")

        blocks: List[Block] = []
        page_span_sizes: List[float] = []
        for bidx, block in enumerate(text_dict.get("blocks", [])):
            kind = "text" if block.get("type", 0) == 0 else "image"
            block_id = f"p{page_index+1}_b{bidx+1}"
            bbox = _bbox_from_tuple(tuple(block.get("bbox", (0, 0, 0, 0))))

            lines: List[TextLine] = []
            if kind == "text":
                for line in block.get("lines", []):
                    line_bbox = _bbox_from_tuple(tuple(line.get("bbox", (0, 0, 0, 0))))
                    spans: List[TextSpan] = []
                    for span in line.get("spans", []):
                        size_val = float(span.get("size")) if span.get("size") is not None else None
                        if size_val is not None:
                            page_span_sizes.append(size_val)
                        spans.append(
                            TextSpan(
                                text=span.get("text", ""),
                                bbox=_bbox_from_tuple(tuple(span.get("bbox", (0, 0, 0, 0)))),
                                font=span.get("font"),
                                size=size_val,
                                color=str(span.get("color")) if span.get("color") is not None else None,
                                flags=span.get("flags"),
                            )
                        )
                    lines.append(TextLine(bbox=line_bbox, spans=spans))

                blocks.append(
                    Block(id=block_id, kind=kind, bbox=bbox, lines=lines)
                )
            else:
                # 处理图像块
                image_ref = None
                if extract_images:
                    try:
                        # 获取图像数据
                        image_list = page.get_images()
                        if image_list:
                            # 找到对应的图像
                            for img_index, img in enumerate(image_list):
                                img_rect = fitz.Rect(img[0:4])  # 图像边界框
                                block_rect = fitz.Rect(bbox.x0, bbox.y0, bbox.x1, bbox.y1)
                                
                                # 检查图像是否在当前块区域内
                                if img_rect.intersects(block_rect):
                                    # 提取图像
                                    xref = img[0]
                                    pix = fitz.Pixmap(doc, xref)
                                    
                                    # 生成图像文件名
                                    img_hash = hashlib.md5(f"{path}_{page_index}_{bidx}_{img_index}".encode()).hexdigest()[:8]
                                    img_filename = f"img_p{page_index+1}_b{bidx+1}_{img_hash}.png"
                                    img_path = temp_dir / img_filename
                                    
                                    # 保存图像
                                    if pix.n - pix.alpha < 4:  # 灰度或RGB
                                        pix.save(str(img_path))
                                    else:  # CMYK
                                        pix1 = fitz.Pixmap(fitz.csRGB, pix)
                                        pix1.save(str(img_path))
                                        pix1 = None
                                    
                                    pix = None
                                    image_ref = img_filename
                                    break
                    except Exception as e:
                        print(f"Warning: Failed to extract image for block {block_id}: {e}")
                
                blocks.append(
                    Block(id=block_id, kind=kind, bbox=bbox, image_ref=image_ref)
                )



        page_model = Page(
            index=page_index + 1,
            width=float(page.rect.width),
            height=float(page.rect.height),
            rotation=int(page.rotation or 0),
            blocks=blocks,
        )
        pages.append(page_model)

    document = Document(
        source=DocSourceRef(file=path, page=None, slide=None, block_ids=None),
        pages=pages,
        extracted_at=datetime.utcnow().isoformat(),
        engine="pymupdf",
        engine_version=str(fitz.VersionBind),
    )
    doc.close()
    return document


def detect_pdf_layout(pdf_path: str, config_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    使用PDF-Extract-Kit的布局检测功能分析PDF文件
    
    Args:
        pdf_path: PDF文件路径
        config_path: 配置文件路径，如果为None则使用默认配置
        
    Returns:
        布局检测结果字典，如果失败则返回None
    """
    try:
        # 添加PDF-Extract-Kit到Python路径
        pdf_extract_kit_path = Path(__file__).parent.parent.parent.parent / "third_party" / "PDF-Extract-Kit-main"
        if not pdf_extract_kit_path.exists():
            print(f"Warning: PDF-Extract-Kit not found at {pdf_extract_kit_path}")
            return None
        
        sys.path.insert(0, str(pdf_extract_kit_path))
        
        # 导入必要的模块
        from pdf_extract_kit.utils.config_loader import load_config, initialize_tasks_and_models
        
        # 确保模型被正确导入和注册
        import pdf_extract_kit.tasks.layout_detection.models.yolo
        
        # 如果没有提供配置文件，使用默认配置
        if config_path is None:
            config_path = pdf_extract_kit_path / "configs" / "layout_detection_geekaca.yaml"
        
        if not Path(config_path).exists():
            print(f"Warning: Config file not found at {config_path}")
            return None
        
        # 加载配置
        config = load_config(str(config_path))
        if config is None:
            print("Warning: Failed to load config")
            return None
        
        # 初始化任务和模型
        task_instances = initialize_tasks_and_models(config)
        
        # 获取布局检测任务实例
        layout_detection_task = task_instances.get('layout_detection')
        if layout_detection_task is None:
            print("Warning: layout_detection task not found in config")
            return None
        
        # 从参数获取输入路径，参考layout_detection.py的实现
        input_data = os.path.abspath(pdf_path)  # 转换为绝对路径
        result_path = config.get('outputs', 'outputs/layout_detection')
        
        # 调用布局检测，完全基于config
        detection_results = layout_detection_task.predict_pdfs(input_data, result_path)
        
        # 清理Python路径
        sys.path.pop(0)
        
        # 遍历detection_results并保存figure类型图片
        figures_saved = []
        if detection_results:
            try:
                # 创建figures输出目录
                figures_dir = Path("data/outputs/figures")
                figures_dir.mkdir(parents=True, exist_ok=True)
                
                print(f"正在保存figure类型图片到: {figures_dir}")
                
                # 重新打开PDF以获取页面图片
                doc = fitz.open(pdf_path)
                
                for i, result in enumerate(detection_results):
                    if hasattr(result, 'boxes') and hasattr(result.boxes, 'xyxy') and hasattr(result.boxes, 'cls'):
                        boxes = result.boxes.xyxy
                        classes = result.boxes.cls
                        scores = result.boxes.conf
                        
                        # 检查是否有figure类型（根据YOLO模型的类别映射，figure通常是类别3）
                        figure_indices = []
                        for j, cls in enumerate(classes):
                            if int(cls) == 3:  # figure类别
                                figure_indices.append(j)
                        
                        if figure_indices:
                            print(f"  第{i+1}页发现 {len(figure_indices)} 个figure对象")
                            
                            # 获取当前页面的图片 - 使用144 DPI以匹配YOLO模型的训练
                            page = doc[i]
                            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 144 DPI = 72 * 2
                            
                            # 保存每个figure的图片
                            for j, idx in enumerate(figure_indices):
                                bbox = boxes[idx]
                                score = scores[idx]
                                
                                # 转换为整数坐标
                                x1, y1, x2, y2 = [int(coord) for coord in bbox]
                                
                                # 裁剪图片区域
                                try:
                                    # 使用PIL裁剪图片
                                    from PIL import Image
                                    import numpy as np
                                    
                                    # 将Pixmap转换为PIL Image
                                    img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                                        pix.height, pix.width, pix.n
                                    )
                                    
                                    if pix.n == 4:  # RGBA
                                        pil_img = Image.fromarray(img_array, 'RGBA')
                                        pil_img = pil_img.convert('RGB')
                                    else:  # RGB
                                        pil_img = Image.fromarray(img_array, 'RGB')
                                    
                                    # 裁剪figure区域
                                    cropped_img = pil_img.crop((x1, y1, x2, y2))
                                    
                                    # 生成figure文件名
                                    figure_filename = f"figure_page_{i+1:02d}_{j+1:02d}_score_{score:.3f}.png"
                                    figure_path = figures_dir / figure_filename
                                    
                                    # 保存图片
                                    cropped_img.save(figure_path, 'PNG')
                                    
                                    figures_saved.append({
                                        'page': i+1,
                                        'figure': j+1,
                                        'score': float(score),
                                        'bbox': bbox.tolist(),
                                        'file': str(figure_path)
                                    })
                                    
                                    print(f"    保存figure {j+1}: {figure_filename}")
                                    
                                except Exception as e:
                                    print(f"    保存figure {j+1}失败: {e}")
                
                doc.close()
                print(f"总共保存了 {len(figures_saved)} 个figure图片")
                
            except Exception as e:
                print(f"Warning: 保存figure图片时出错: {e}")
        
        return {
            'results': detection_results,
            'output_path': result_path,
            'pdf_path': pdf_path,
            'config_path': str(config_path),
            'figures_saved': figures_saved
        }
        
    except ImportError as e:
        print(f"Warning: Failed to import PDF-Extract-Kit modules: {e}")
        return None
    except Exception as e:
        print(f"Warning: Layout detection failed: {e}")
        return None


def extract(
    pdf_path: str, 
    strip_ruby: bool = True, 
    extract_images: bool = True,
    enable_layout_detection: bool = False,
    config_path: Optional[str] = None
) -> Document:
    """
    提取PDF内容并可选地执行布局检测
    
    Args:
        pdf_path: PDF文件路径
        strip_ruby: 是否去除ruby注音
        extract_images: 是否提取图像
        enable_layout_detection: 是否启用布局检测
        config_path: 布局检测配置文件路径
        
    Returns:
        Document对象
    """
    # 首先提取PDF文本内容
    document = extract_pdf_to_document(pdf_path, strip_ruby, extract_images)
    
    # 如果启用布局检测，执行检测
    if enable_layout_detection:
        layout_results = detect_pdf_layout(pdf_path, config_path)
        if layout_results:
            # 将布局检测结果添加到文档元数据中
            if not hasattr(document, 'metadata'):
                document.metadata = {}
            document.metadata['layout_detection'] = layout_results
    
    return document


def _strip_ruby_annotations(document: Document) -> Document:
    """
    去除文档中的ruby注音
    
    Args:
        document: 原始文档对象
        
    Returns:
        去除ruby注音后的文档对象
    """
    def _filter_ruby_line(line: TextLine, size_threshold: float) -> TextLine | None:
        """过滤ruby注音行"""
        if not line.spans:
            return line
        
        span_sizes = [s.size for s in line.spans if s.size is not None]
        avg_size = sum(span_sizes) / len(span_sizes) if span_sizes else None
        
        if avg_size is not None and avg_size <= size_threshold:
            if all(_is_kana_only(s.text) for s in line.spans):
                return None
        
        kept_spans: List[TextSpan] = []
        for s in line.spans:
            if (
                s.size is not None
                and s.size <= size_threshold
                and _is_kana_only(s.text)
            ):
                continue
            kept_spans.append(s)
        
        return TextLine(bbox=line.bbox, spans=kept_spans)
    
    # 处理每个页面
    for page in document.pages:
        # 收集页面中所有spans的字体大小
        page_span_sizes: List[float] = []
        for block in page.blocks:
            if block.kind == "text" and block.lines:
                for line in block.lines:
                    for span in line.spans:
                        if span.size is not None:
                            page_span_sizes.append(span.size)
        
        if page_span_sizes:
            # 计算典型字体大小和阈值
            typical_size = sorted(page_span_sizes)[int(0.5 * (len(page_span_sizes) - 1))]
            size_threshold = 0.7 * typical_size
            
            # 处理每个文本块
            for block in page.blocks:
                if block.kind != "text" or not block.lines:
                    continue
                
                new_lines: List[TextLine] = []
                for line in block.lines:
                    filtered_line = _filter_ruby_line(line, size_threshold)
                    if filtered_line is None:
                        continue
                    new_lines.append(filtered_line)
                
                block.lines = new_lines
    
    return document


def _clean_document_spans(document: Document) -> Document:
    """
    清洗文档中的spans，支持跨行和跨块的合并
    
    Args:
        document: 原始文档对象
        
    Returns:
        清洗后的文档对象
    """
    def _can_merge_spans(span1: TextSpan, span2: TextSpan) -> bool:
        """判断两个span是否可以合并"""
        return (span1.font == span2.font and 
                span1.size == span2.size and 
                span1.color == span2.color and 
                span1.flags == span2.flags)
    
    def _merge_two_spans(span1: TextSpan, span2: TextSpan) -> TextSpan:
        """合并两个spans"""
        merged_text = span1.text + span2.text
        merged_bbox = BoundingBox(
            x0=min(span1.bbox.x0, span2.bbox.x0),
            y0=min(span1.bbox.y0, span2.bbox.y0),
            x1=max(span1.bbox.x1, span2.bbox.x1),
            y1=max(span1.bbox.y1, span2.bbox.y1)
        )
        
        return TextSpan(
            text=merged_text,
            bbox=merged_bbox,
            font=span1.font,
            size=span1.size,
            color=span1.color,
            flags=span1.flags
        )
    
    def _merge_spans_in_line(line: TextLine) -> TextLine:
        """合并一行中可合并的spans"""
        if not line.spans:
            return line
        
        # 首先过滤掉空的spans
        filtered_spans = [span for span in line.spans if span.text and span.text.strip()]
        
        if len(filtered_spans) <= 1:
            return TextLine(bbox=line.bbox, spans=filtered_spans)
        
        merged_spans: List[TextSpan] = []
        current_span = filtered_spans[0]
        
        for next_span in filtered_spans[1:]:
            if _can_merge_spans(current_span, next_span):
                # 合并spans
                current_span = _merge_two_spans(current_span, next_span)
            else:
                merged_spans.append(current_span)
                current_span = next_span
        
        # 添加最后一个span
        merged_spans.append(current_span)
        
        # 重新计算行的边界框
        if merged_spans:
            line_bbox = BoundingBox(
                x0=min(span.bbox.x0 for span in merged_spans),
                y0=min(span.bbox.y0 for span in merged_spans),
                x1=max(span.bbox.x1 for span in merged_spans),
                y1=max(span.bbox.y1 for span in merged_spans)
            )
        else:
            line_bbox = line.bbox
        
        return TextLine(bbox=line_bbox, spans=merged_spans)
    
    def _merge_spans_across_lines(lines: List[TextLine]) -> List[TextLine]:
        """跨行合并spans"""
        if not lines:
            return lines
        
        # 收集所有非空spans
        all_spans: List[TextSpan] = []
        for line in lines:
            cleaned_line = _merge_spans_in_line(line)
            all_spans.extend(cleaned_line.spans)
        
        if len(all_spans) <= 1:
            return lines
        
        # 尝试跨行合并
        merged_spans: List[TextSpan] = []
        current_span = all_spans[0]
        
        for next_span in all_spans[1:]:
            if _can_merge_spans(current_span, next_span):
                # 检查是否应该合并（避免过度合并）
                # 如果两个spans在y轴上的距离过大，不合并
                y_distance = abs(current_span.bbox.y1 - next_span.bbox.y0)
                if y_distance < current_span.bbox.y1 * 0.1:  # 距离小于当前span高度的10%
                    current_span = _merge_two_spans(current_span, next_span)
                else:
                    merged_spans.append(current_span)
                    current_span = next_span
            else:
                merged_spans.append(current_span)
                current_span = next_span
        
        merged_spans.append(current_span)
        
        # 重新组织为行结构
        # 这里使用简单的策略：按y坐标分组
        if not merged_spans:
            return lines
        
        # 按y坐标排序
        merged_spans.sort(key=lambda s: (s.bbox.y0, s.bbox.x0))
        
        # 重新分组为行
        new_lines: List[TextLine] = []
        current_line_spans: List[TextSpan] = []
        current_y = merged_spans[0].bbox.y0
        
        for span in merged_spans:
            # 如果y坐标差异较大，开始新行
            if abs(span.bbox.y0 - current_y) > span.bbox.y1 * 0.2:  # 20%的容差
                if current_line_spans:
                    # 创建新行
                    line_bbox = BoundingBox(
                        x0=min(s.bbox.x0 for s in current_line_spans),
                        y0=min(s.bbox.y0 for s in current_line_spans),
                        x1=max(s.bbox.x1 for s in current_line_spans),
                        y1=max(s.bbox.y1 for s in current_line_spans)
                    )
                    new_lines.append(TextLine(bbox=line_bbox, spans=current_line_spans))
                    current_line_spans = []
                current_y = span.bbox.y0
            
            current_line_spans.append(span)
        
        # 添加最后一行
        if current_line_spans:
            line_bbox = BoundingBox(
                x0=min(s.bbox.x0 for s in current_line_spans),
                y0=min(s.bbox.y0 for s in current_line_spans),
                x1=max(s.bbox.x1 for s in current_line_spans),
                y1=max(s.bbox.y1 for s in current_line_spans)
            )
            new_lines.append(TextLine(bbox=line_bbox, spans=current_line_spans))
        
        return new_lines
    
    def _merge_spans_across_blocks(blocks: List[Block]) -> List[Block]:
        """跨块合并spans"""
        if not blocks:
            return blocks
        
        # 只处理文本块
        text_blocks = [b for b in blocks if b.kind == "text" and b.lines]
        non_text_blocks = [b for b in blocks if b.kind != "text" or not b.lines]
        
        if not text_blocks:
            return blocks
        
        # 收集所有文本块的行
        all_lines: List[TextLine] = []
        for block in text_blocks:
            all_lines.extend(block.lines)
        
        # 跨行合并
        merged_lines = _merge_spans_across_lines(all_lines)
        
        # 重新组织为块结构
        # 这里使用简单的策略：按y坐标分组
        if not merged_lines:
            return blocks
        
        # 按y坐标排序
        merged_lines.sort(key=lambda l: (l.bbox.y0, l.bbox.x0))
        
        # 重新分组为块
        new_blocks: List[Block] = []
        current_block_lines: List[TextLine] = []
        current_y = merged_lines[0].bbox.y0
        
        for line in merged_lines:
            # 如果y坐标差异较大，开始新块
            if abs(line.bbox.y0 - current_y) > line.bbox.y1 * 0.3:  # 30%的容差
                if current_block_lines:
                    # 创建新块
                    block_bbox = BoundingBox(
                        x0=min(l.bbox.x0 for l in current_block_lines),
                        y0=min(l.bbox.y0 for l in current_block_lines),
                        x1=max(l.bbox.x1 for l in current_block_lines),
                        y1=max(l.bbox.y1 for l in current_block_lines)
                    )
                    new_blocks.append(Block(
                        id=f"merged_b{len(new_blocks)+1}",
                        kind="text",
                        bbox=block_bbox,
                        lines=current_block_lines
                    ))
                    current_block_lines = []
                current_y = line.bbox.y0
            
            current_block_lines.append(line)
        
        # 添加最后一个块
        if current_block_lines:
            block_bbox = BoundingBox(
                x0=min(l.bbox.x0 for l in current_block_lines),
                y0=min(l.bbox.y0 for l in current_block_lines),
                x1=max(l.bbox.x1 for l in current_block_lines),
                y1=max(l.bbox.y1 for l in current_block_lines)
            )
            new_blocks.append(Block(
                id=f"merged_b{len(new_blocks)+1}",
                kind="text",
                bbox=block_bbox,
                lines=current_block_lines
            ))
        
        # 添加非文本块
        new_blocks.extend(non_text_blocks)
        
        return new_blocks
    
    def _clean_page_spans(page: Page) -> Page:
        """清洗页面中的spans"""
        # 跨块合并
        cleaned_blocks = _merge_spans_across_blocks(page.blocks)
        
        return Page(
            index=page.index,
            width=page.width,
            height=page.height,
            rotation=page.rotation,
            blocks=cleaned_blocks
        )
    
    # 清洗每个页面
    cleaned_pages = [_clean_page_spans(page) for page in document.pages]
    
    # 创建清洗后的文档
    cleaned_document = Document(
        source=document.source,
        pages=cleaned_pages,
        extracted_at=document.extracted_at,
        engine=document.engine,
        engine_version=document.engine_version
    )
    
    return cleaned_document


def _filter_placeholder_characters(document: Document) -> Document:
    """
    过滤文档中的占位符字符，如全角空格\u3000等
    
    Args:
        document: 原始文档对象
        
    Returns:
        过滤后的文档对象
    """
    def _clean_text(text: str) -> str:
        """清理文本中的占位符字符"""
        if not text:
            return text
        
        # 过滤全角空格\u3000和其他常见的占位符字符
        cleaned = text.replace('\u3000', ' ')  # 全角空格 -> 半角空格
        
        # 过滤其他可能的占位符字符
        # \u00A0: 不间断空格
        # \u2000-\u200F: 各种空格字符
        # \u2028: 行分隔符
        # \u2029: 段落分隔符
        cleaned = cleaned.replace('\u00A0', ' ')  # 不间断空格 -> 半角空格
        cleaned = cleaned.replace('\u2000', ' ')  # 四分之一em空格
        cleaned = cleaned.replace('\u2001', ' ')  # 半em空格
        cleaned = cleaned.replace('\u2002', ' ')  # em空格
        cleaned = cleaned.replace('\u2003', ' ')  # em空格
        cleaned = cleaned.replace('\u2004', ' ')  # 三分之一em空格
        cleaned = cleaned.replace('\u2005', ' ')  # 四分之一em空格
        cleaned = cleaned.replace('\u2006', ' ')  # 六分之一em空格
        cleaned = cleaned.replace('\u2007', ' ')  # 数字空格
        cleaned = cleaned.replace('\u2008', ' ')  # 标点空格
        cleaned = cleaned.replace('\u2009', ' ')  # 薄空格
        cleaned = cleaned.replace('\u200A', ' ')  # 头发空格
        cleaned = cleaned.replace('\u200B', '')   # 零宽空格（完全移除）
        cleaned = cleaned.replace('\u200C', '')   # 零宽非连接符（完全移除）
        cleaned = cleaned.replace('\u200D', '')   # 零宽连接符（完全移除）
        cleaned = cleaned.replace('\u200E', '')   # 从左到右标记（完全移除）
        cleaned = cleaned.replace('\u200F', '')   # 从右到左标记（完全移除）
        cleaned = cleaned.replace('\u2028', ' ')  # 行分隔符 -> 空格
        cleaned = cleaned.replace('\u2029', ' ')  # 段落分隔符 -> 空格
        cleaned = cleaned.replace('\uFEFF', '')   # 字节顺序标记（完全移除）
        
        # 清理多余的空格
        cleaned = ' '.join(cleaned.split())
        
        return cleaned
    
    # 处理每个页面的文本
    for page in document.pages:
        for block in page.blocks:
            if block.kind == "text" and block.lines:
                for line in block.lines:
                    for span in line.spans:
                        if span.text:
                            # 清理span文本
                            cleaned_text = _clean_text(span.text)
                            if cleaned_text != span.text:
                                span.text = cleaned_text
    
    return document


def extract_pdf_to_document(path: str, strip_ruby: bool = True, extract_images: bool = True, clean_spans: bool = True) -> Document:
    """
    提取PDF内容并返回Document对象
    
    Args:
        path: PDF文件路径
        strip_ruby: 是否去除ruby注音
        extract_images: 是否提取图像
        clean_spans: 是否清洗和合并spans
        
    Returns:
        Document对象
    """
    # 调用内部方法提取PDF
    document = _extract_pdf_to_document(path, extract_images)
    
    # 如果启用ruby注音去除，先处理ruby注音
    if strip_ruby:
        document = _strip_ruby_annotations(document)
    
    # 如果启用清洗，则清洗spans
    if clean_spans:
        document = _clean_document_spans(document)
    
    # 过滤占位符字符
    document = _filter_placeholder_characters(document)
    
    return document


