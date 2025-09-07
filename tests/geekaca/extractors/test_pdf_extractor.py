import json
import tempfile
from pathlib import Path
from unittest import TestCase

from geekaca.extractors.pdf_extractor import extract


class TestPDFExtractor(TestCase):
    """PDF抽取器单元测试"""

    def setUp(self):
        """测试前准备"""
        self.test_pdf_path = Path("data/Y_L12_cn.pdf")
        self.assertTrue(
            self.test_pdf_path.exists(),
            f"测试PDF文件不存在: {self.test_pdf_path}"
        )

    def test_extract_pdf_to_document(self):
        """测试PDF结构化抽取功能"""
        # 执行抽取
        document = extract(str(self.test_pdf_path), strip_ruby=True, extract_images=True)
        
        # 基本验证
        self.assertIsNotNone(document)
        self.assertIsNotNone(document.pages)
        self.assertGreater(len(document.pages), 0)
        
        # 输出目录
        output_dir = Path("data/outputs")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存结构化JSON
        json_output_path = output_dir / "test_extract_pdf_structure.json"
        with open(json_output_path, 'w', encoding='utf-8') as f:
            json.dump(document.model_dump(), f, ensure_ascii=False, indent=2)
        
        # 生成文本报告
        report_path = output_dir / "test_extract_pdf_structure_report.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("PDF结构化抽取测试报告\n")
            f.write("=" * 50 + "\n\n")
            
            # 文档基本信息
            f.write("📄 文档信息:\n")
            f.write(f"   - 页数: {len(document.pages)}\n")
            f.write(f"   - 引擎: {document.engine}\n")
            f.write(f"   - 引擎版本: {document.engine_version}\n")
            f.write(f"   - 抽取时间: {document.extracted_at}\n")
            f.write(f"   - 总块数: {sum(len(p.blocks) for p in document.pages)}\n")
            f.write(f"   - 文本块数: {sum(len([b for b in p.blocks if b.kind == 'text']) for p in document.pages)}\n")
            f.write(f"   - 图片块数: {sum(len([b for b in p.blocks if b.kind == 'image']) for p in document.pages)}\n\n")
            
            # 逐页打印内容
            for page_idx, page in enumerate(document.pages):
                f.write(f"📖 第 {page.index} 页 (索引: {page_idx}):\n")
                f.write(f"   - 尺寸: {page.width} x {page.height}\n")
                f.write(f"   - 旋转: {page.rotation}°\n")
                f.write(f"   - 块数: {len(page.blocks)}\n")
                
                # 统计块类型
                text_blocks = [b for b in page.blocks if b.kind == "text"]
                image_blocks = [b for b in page.blocks if b.kind == "image"]
                f.write(f"   - 文本块: {len(text_blocks)}\n")
                f.write(f"   - 图片块: {len(image_blocks)}\n")
                
                # 打印文本块内容
                for block_idx, block in enumerate(text_blocks):
                    f.write(f"\n   📝 文本块 {block_idx + 1} (ID: {block.id}):\n")
                    
                    if not block.lines:
                        f.write("     (无文本行)\n")
                        continue
                    
                    for line_idx, line in enumerate(block.lines):
                        if not line.spans:
                            continue
                        
                        # 合并span文本
                        line_text = "".join(span.text for span in line.spans)
                        if line_text.strip():  # 只打印非空行
                            f.write(f"     行 {line_idx + 1}: {repr(line_text)}\n")
                            
                            # 打印span详细信息
                            for span_idx, span in enumerate(line.spans):
                                if span.text.strip():
                                    font_info = f"字体:{span.font}" if span.font else "默认字体"
                                    size_info = f"字号:{span.size}" if span.size else "默认字号"
                                    f.write(f"       Span {span_idx + 1}: {repr(span.text)} ({font_info}, {size_info})\n")
        
        # 打印文档基本信息到控制台
        print(f"\n📄 文档信息:")
        print(f"   - 页数: {len(document.pages)}")
        print(f"   - 引擎: {document.engine}")
        print(f"   - 引擎版本: {document.engine_version}")
        print(f"   - 抽取时间: {document.extracted_at}")
        print(f"   - 总块数: {sum(len(p.blocks) for p in document.pages)}")
        print(f"   - 文本块数: {sum(len([b for b in p.blocks if b.kind == 'text']) for p in document.pages)}")
        print(f"   - 图片块数: {sum(len([b for b in p.blocks if b.kind == 'image']) for p in document.pages)}")
        
        print(f"\n💾 输出文件:")
        print(f"   - JSON数据: {json_output_path}")
        print(f"   - 文本报告: {report_path}")
        
        # 验证输出文件
        self.assertTrue(json_output_path.exists())
        self.assertTrue(report_path.exists())
        self.assertGreater(json_output_path.stat().st_size, 0)
        self.assertGreater(report_path.stat().st_size, 0)
        
        # 验证图像抽取
        image_blocks = [b for page in document.pages for b in page.blocks if b.kind == "image"]
        if image_blocks:
            print(f"   - 图像块数: {len(image_blocks)}")
            extracted_images = [b for b in image_blocks if b.image_ref is not None]
            print(f"   - 成功抽取图像: {len(extracted_images)}")
            
            # 检查图像文件是否存在
            temp_dir = Path("data/temp")
            for block in extracted_images:
                img_path = temp_dir / block.image_ref
                if img_path.exists():
                    print(f"     ✓ {block.image_ref} ({img_path.stat().st_size} bytes)")
                else:
                    print(f"     ✗ {block.image_ref} (文件不存在)")


if __name__ == "__main__":
    import unittest
    unittest.main(verbosity=2)
