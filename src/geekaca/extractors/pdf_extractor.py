from __future__ import annotations

import hashlib
import os
from datetime import datetime
from pathlib import Path
from typing import List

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


def extract_pdf_to_document(path: str, strip_ruby: bool = True, extract_images: bool = True) -> Document:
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

        if strip_ruby and page_span_sizes:
            typical_size = sorted(page_span_sizes)[int(0.5 * (len(page_span_sizes) - 1))]
            size_threshold = 0.7 * typical_size

            def filter_line(line: TextLine) -> TextLine | None:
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

            for b in blocks:
                if b.kind != "text" or not b.lines:
                    continue
                new_lines: List[TextLine] = []
                for ln in b.lines:
                    fl = filter_line(ln)
                    if fl is None:
                        continue
                    new_lines.append(fl)
                b.lines = new_lines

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


