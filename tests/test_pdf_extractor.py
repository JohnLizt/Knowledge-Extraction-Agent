import json
import tempfile
from pathlib import Path
from unittest import TestCase

from geekaca.extractors.pdf_extractor import extract_pdf_to_document, detect_pdf_layout, extract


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
        document = extract_pdf_to_document(str(self.test_pdf_path), strip_ruby=True, extract_images=True)
        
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

    def test_extract_with_ruby_stripping(self):
        """测试去振假名功能"""
        # 开启去振假名
        doc_with_stripping = extract_pdf_to_document(str(self.test_pdf_path), strip_ruby=True)
        
        # 关闭去振假名
        doc_without_stripping = extract_pdf_to_document(str(self.test_pdf_path), strip_ruby=False)
        
        # 比较文本长度
        def get_text_length(doc):
            total_length = 0
            for page in doc.pages[:2]:  # 只比较前2页
                for block in page.blocks:
                    if block.kind == "text" and block.lines:
                        for line in block.lines:
                            for span in line.spans:
                                total_length += len(span.text)
            return total_length
        
        length_with = get_text_length(doc_with_stripping)
        length_without = get_text_length(doc_without_stripping)
        
        print(f"\n🔍 去振假名效果对比:")
        print(f"   - 开启去振假名文本长度: {length_with}")
        print(f"   - 关闭去振假名文本长度: {length_without}")
        print(f"   - 减少字符数: {length_without - length_with}")
        print(f"   - 减少比例: {((length_without - length_with) / length_without * 100):.1f}%")
        
        # 验证去振假名确实减少了文本长度
        self.assertLess(length_with, length_without)

    def test_document_schema_validation(self):
        """测试文档schema验证"""
        document = extract_pdf_to_document(str(self.test_pdf_path))
        
        # 验证文档结构
        self.assertIsNotNone(document.source)
        self.assertEqual(document.source.file, str(self.test_pdf_path))
        self.assertEqual(document.engine, "pymupdf")
        
        # 验证页面结构
        for page in document.pages:
            self.assertIsInstance(page.index, int)
            self.assertGreater(page.index, 0)
            self.assertIsInstance(page.width, float)
            self.assertIsInstance(page.height, float)
            self.assertIsInstance(page.blocks, list)
            
            # 验证块结构
            for block in page.blocks:
                self.assertIn(block.kind, ["text", "image"])
                self.assertIsInstance(block.id, str)
                self.assertIsNotNone(block.bbox)
                
                if block.kind == "text" and block.lines:
                    for line in block.lines:
                        self.assertIsNotNone(line.bbox)
                        self.assertIsInstance(line.spans, list)
                        
                        for span in line.spans:
                            self.assertIsInstance(span.text, str)
                            self.assertIsNotNone(span.bbox)

    def test_json_serialization(self):
        """测试JSON序列化"""
        document = extract_pdf_to_document(str(self.test_pdf_path))
        
        # 序列化为JSON
        json_str = document.model_dump_json(indent=2)
        self.assertIsInstance(json_str, str)
        
        # 反序列化验证
        parsed_data = json.loads(json_str)
        self.assertIn("pages", parsed_data)
        self.assertIn("source", parsed_data)
        self.assertIn("engine", parsed_data)
        
        print(f"\n💾 JSON序列化测试通过")
        print(f"   - JSON字符串长度: {len(json_str)}")
        print(f"   - 反序列化成功")

    def test_temp_file_output(self):
        """测试临时文件输出"""
        document = extract_pdf_to_document(str(self.test_pdf_path))
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(document.model_dump(), f, ensure_ascii=False, indent=2)
            temp_path = f.name
        
        try:
            # 验证文件存在且可读
            self.assertTrue(Path(temp_path).exists())
            
            # 读取并验证内容
            with open(temp_path, 'r', encoding='utf-8') as f:
                loaded_data = json.load(f)
            
            self.assertIn("pages", loaded_data)
            self.assertEqual(len(loaded_data["pages"]), len(document.pages))
            
            print(f"\n📁 临时文件输出测试通过")
            print(f"   - 临时文件路径: {temp_path}")
            print(f"   - 文件大小: {Path(temp_path).stat().st_size} bytes")
            
        finally:
            # 清理临时文件
            Path(temp_path).unlink(missing_ok=True)

    # def test_image_extraction(self):
    #     """测试MuPDF的图像抽取功能"""
    #     # 清理之前的图像文件
    #     temp_dir = Path("data/temp")
    #     for img_file in temp_dir.glob("*.png"):
    #         img_file.unlink()
        
    #     # 执行图像抽取
    #     document = extract_pdf_to_document(str(self.test_pdf_path), extract_images=True)
        
    #     # 统计图像块
    #     image_blocks = [b for page in document.pages for b in page.blocks if b.kind == "image"]
    #     extracted_images = [b for b in image_blocks if b.image_ref is not None]
        
    #     print(f"\n🖼️ 图像抽取结果:")
    #     print(f"   - 总图像块数: {len(image_blocks)}")
    #     print(f"   - 成功抽取图像: {len(extracted_images)}")
        
    #     # 验证抽取的图像文件
    #     for block in extracted_images:
    #         img_path = temp_dir / block.image_ref
    #         self.assertTrue(img_path.exists(), f"图像文件不存在: {img_path}")
    #         self.assertGreater(img_path.stat().st_size, 0, f"图像文件为空: {img_path}")
    #         print(f"   ✓ {block.image_ref} ({img_path.stat().st_size} bytes)")
        
    #     # 测试不抽取图像的情况
    #     document_no_images = extract_pdf_to_document(str(self.test_pdf_path), extract_images=False)
    #     image_blocks_no_extract = [b for page in document_no_images.pages for b in page.blocks if b.kind == "image"]
    #     extracted_images_no_extract = [b for b in image_blocks_no_extract if b.image_ref is not None]
        
    #     print(f"   - 不抽取图像时: {len(extracted_images_no_extract)} 个图像引用")
    #     self.assertEqual(len(extracted_images_no_extract), 0, "不抽取图像时应该有0个图像引用")

    def test_layout_detection(self):
        """测试PDF布局检测功能"""
        print(f"\n🔍 测试PDF布局检测功能...")
        
        # 测试仅布局检测
        layout_results = detect_pdf_layout(str(self.test_pdf_path))
        
        if layout_results:
            print("✅ 布局检测成功!")
            print(f"   - 输出路径: {layout_results['output_path']}")
            print(f"   - 配置文件: {layout_results['config_path']}")
            print(f"   - 检测结果类型: {type(layout_results['results'])}")
            
            if layout_results['results']:
                print(f"   - 结果数量: {len(layout_results['results'])}")
                
                # 验证检测结果结构
                self.assertIsInstance(layout_results['results'], list)
                self.assertGreater(len(layout_results['results']), 0)
                
                # 检查第一页的结果
                first_result = layout_results['results'][0]
                if hasattr(first_result, 'boxes') and hasattr(first_result.boxes, 'xyxy'):
                    boxes = first_result.boxes.xyxy
                    classes = first_result.boxes.cls
                    scores = first_result.boxes.conf
                    
                    print(f"   - 第1页检测对象数: {len(boxes)}")
                    self.assertGreater(len(boxes), 0, "应该检测到至少一个对象")
                    
                    # 统计figure类型
                    figure_count = sum(1 for cls in classes if int(cls) == 3)
                    print(f"   - 第1页figure数量: {figure_count}")
                    
                    # 验证坐标格式
                    for i, bbox in enumerate(boxes):
                        self.assertEqual(len(bbox), 4, f"边界框 {i} 应该有4个坐标值")
                        x1, y1, x2, y2 = bbox
                        self.assertLess(x1, x2, f"边界框 {i} x1应该小于x2")
                        self.assertLess(y1, y2, f"边界框 {i} y1应该小于y2")
                
                # 验证figure图片保存
                if 'figures_saved' in layout_results:
                    figures_saved = layout_results['figures_saved']
                    print(f"   - 保存的figure图片数: {len(figures_saved)}")
                    
                    if figures_saved:
                        # 检查输出目录
                        figures_dir = Path("data/outputs/figures")
                        self.assertTrue(figures_dir.exists(), "figures输出目录应该存在")
                        
                        # 验证保存的图片文件
                        for figure_info in figures_saved[:3]:  # 只检查前3个
                            img_path = Path(figure_info['file'])
                            self.assertTrue(img_path.exists(), f"figure图片文件应该存在: {img_path}")
                            self.assertGreater(img_path.stat().st_size, 0, f"figure图片文件不应该为空: {img_path}")
                            
                            print(f"     ✓ {img_path.name} ({img_path.stat().st_size} bytes)")
                            
                            # 验证figure信息结构
                            self.assertIn('page', figure_info)
                            self.assertIn('figure', figure_info)
                            self.assertIn('score', figure_info)
                            self.assertIn('bbox', figure_info)
                            self.assertIn('file', figure_info)
                            
                            self.assertIsInstance(figure_info['page'], int)
                            self.assertIsInstance(figure_info['figure'], int)
                            self.assertIsInstance(figure_info['score'], float)
                            self.assertIsInstance(figure_info['bbox'], list)
                            self.assertIsInstance(figure_info['file'], str)
        else:
            print("❌ 布局检测失败")
            self.fail("布局检测应该成功")

    def test_extract_with_layout_detection(self):
        """测试完整提取+布局检测功能"""
        print(f"\n🔍 测试完整提取+布局检测功能...")
        
        # 执行完整提取+布局检测
        document = extract(
            str(self.test_pdf_path), 
            strip_ruby=True, 
            extract_images=True,
            enable_layout_detection=True
        )
        
        # 验证文档结构
        self.assertIsNotNone(document)
        self.assertIsNotNone(document.pages)
        self.assertGreater(len(document.pages), 0)
        
        # 验证布局检测结果是否添加到元数据中
        self.assertTrue(hasattr(document, 'metadata'), "文档应该有metadata属性")
        self.assertIn('layout_detection', document.metadata, "metadata应该包含layout_detection")
        
        layout_metadata = document.metadata['layout_detection']
        self.assertIsNotNone(layout_metadata, "layout_detection元数据不应该为空")
        
        print("✅ 完整提取+布局检测成功!")
        print(f"   - 文档页数: {len(document.pages)}")
        print(f"   - 布局检测结果: {type(layout_metadata)}")
        
        # 验证布局检测结果
        if layout_metadata and 'results' in layout_metadata:
            results = layout_metadata['results']
            print(f"   - 检测结果数量: {len(results)}")
            self.assertGreater(len(results), 0, "应该有检测结果")
            
            # 验证figure图片保存
            if 'figures_saved' in layout_metadata:
                figures_saved = layout_metadata['figures_saved']
                print(f"   - 保存的figure图片数: {len(figures_saved)}")
                
                if figures_saved:
                    # 检查输出目录
                    figures_dir = Path("data/outputs/figures")
                    self.assertTrue(figures_dir.exists(), "figures输出目录应该存在")
                    
                    # 统计图片文件
                    png_files = list(figures_dir.glob("*.png"))
                    print(f"   - figures目录中的PNG文件数: {len(png_files)}")
                    self.assertGreater(len(png_files), 0, "应该存在figure图片文件")

    def test_span_cleaning(self):
        """测试span清洗功能"""
        print(f"\n🧹 测试Span清洗功能...")
        
        # 测试1: 不启用清洗
        print("   1. 测试不启用清洗...")
        document_no_clean = extract_pdf_to_document(str(self.test_pdf_path), clean_spans=False)
        
        # 统计原始spans数量
        total_spans_no_clean = 0
        for page in document_no_clean.pages:
            for block in page.blocks:
                if block.kind == "text" and block.lines:
                    for line in block.lines:
                        total_spans_no_clean += len(line.spans)
        
        print(f"      原始spans总数: {total_spans_no_clean}")
        
        # 测试2: 启用清洗
        print("   2. 测试启用清洗...")
        document_clean = extract_pdf_to_document(str(self.test_pdf_path), clean_spans=True)
        
        # 统计清洗后的spans数量
        total_spans_clean = 0
        for page in document_clean.pages:
            for block in page.blocks:
                if block.kind == "text" and block.lines:
                    for line in block.lines:
                        total_spans_clean += len(line.spans)
        
        print(f"      清洗后spans总数: {total_spans_clean}")
        print(f"      减少的spans数量: {total_spans_no_clean - total_spans_clean}")
        print(f"      减少比例: {((total_spans_no_clean - total_spans_clean) / total_spans_no_clean * 100):.1f}%")
        
        # 验证清洗确实有效果
        self.assertLess(total_spans_clean, total_spans_no_clean, "清洗后spans数量应该减少")
        self.assertGreater((total_spans_no_clean - total_spans_clean) / total_spans_no_clean, 0.05, "清洗效果应该至少减少5%的spans")
        
        # 测试3: 检查清洗效果
        print("   3. 检查清洗效果...")
        
        # 选择第一页的第一个文本块进行详细分析
        first_page = document_clean.pages[0]
        text_blocks = [b for b in first_page.blocks if b.kind == "text"]
        
        if text_blocks:
            first_text_block = text_blocks[0]
            print(f"      第1页第1个文本块:")
            print(f"        - 块ID: {first_text_block.id}")
            print(f"        - 行数: {len(first_text_block.lines)}")
            
            # 分析前几行
            for i, line in enumerate(first_text_block.lines[:3]):
                print(f"        - 第{i+1}行:")
                print(f"          行spans数: {len(line.spans)}")
                print(f"          行文本: {repr(''.join(span.text for span in line.spans))}")
                
                # 检查spans的字体和字号
                for j, span in enumerate(line.spans):
                    font_info = f"字体:{span.font}" if span.font else "默认字体"
                    size_info = f"字号:{span.size}" if span.size else "默认字号"
                    print(f"            Span {j+1}: {repr(span.text)} ({font_info}, {size_info})")
        
        # 测试4: 详细分析spans分布
        print("   4. 详细分析spans分布...")
        
        # 分析清洗前的文档
        print("      清洗前文档分析:")
        for page_idx, page in enumerate(document_no_clean.pages[:5]):  # 只分析前5页
            page_spans = 0
            multi_span_lines = 0
            potential_merge_lines = 0
            
            for block in page.blocks:
                if block.kind == "text" and block.lines:
                    for line in block.lines:
                        page_spans += len(line.spans)
                        if len(line.spans) > 1:
                            multi_span_lines += 1
                            # 检查是否有可合并的spans
                            for i in range(len(line.spans) - 1):
                                span1 = line.spans[i]
                                span2 = line.spans[i + 1]
                                if (span1.font == span2.font and 
                                    span1.size == span2.size and 
                                    span1.color == span2.color and 
                                    span1.flags == span2.flags):
                                    potential_merge_lines += 1
                                    break
            
            print(f"        第{page_idx+1}页: {page_spans}个spans, {multi_span_lines}行多span, {potential_merge_lines}行可合并")
        
        # 分析清洗后的文档
        print("      清洗后文档分析:")
        for page_idx, page in enumerate(document_clean.pages[:5]):  # 只分析前5页
            page_spans = 0
            multi_span_lines = 0
            
            for block in page.blocks:
                if block.kind == "text" and block.lines:
                    for line in block.lines:
                        page_spans += len(line.spans)
                        if len(line.spans) > 1:
                            multi_span_lines += 1
            
            print(f"        第{page_idx+1}页: {page_spans}个spans, {multi_span_lines}行多span")
        
        # 测试5: 验证边界框计算
        print("   5. 验证边界框计算...")
        
        # 检查是否有空的spans
        empty_spans_count = 0
        for page in document_clean.pages:
            for block in page.blocks:
                if block.kind == "text" and block.lines:
                    for line in block.lines:
                        for span in line.spans:
                            if not span.text.strip():
                                empty_spans_count += 1
        
        print(f"      空文本spans数量: {empty_spans_count}")
        
        # 验证清洗后没有空spans
        self.assertEqual(empty_spans_count, 0, "清洗后不应该有空文本spans")
        
        # 测试6: 保存清洗前后对比
        print("   6. 保存清洗前后对比...")
        
        output_dir = Path("data/outputs")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存清洗前的文档
        json_before_path = output_dir / "test_span_cleaning_before.json"
        with open(json_before_path, 'w', encoding='utf-8') as f:
            json.dump(document_no_clean.model_dump(), f, ensure_ascii=False, indent=2)
        
        # 保存清洗后的文档
        json_after_path = output_dir / "test_span_cleaning_after.json"
        with open(json_after_path, 'w', encoding='utf-8') as f:
            json.dump(document_clean.model_dump(), f, ensure_ascii=False, indent=2)
        
        print(f"      清洗前文档: {json_before_path}")
        print(f"      清洗后文档: {json_after_path}")
        
        # 验证输出文件
        self.assertTrue(json_before_path.exists())
        self.assertTrue(json_after_path.exists())
        self.assertGreater(json_before_path.stat().st_size, 0)
        self.assertGreater(json_after_path.stat().st_size, 0)
        
        print("   ✅ Span清洗测试完成!")

    def test_placeholder_character_filtering(self):
        """测试占位符字符过滤功能"""
        print(f"\n🧹 测试占位符字符过滤功能...")
        
        # 创建一个包含占位符字符的测试文档
        from geekaca.schemas.document_schema import Document, Page, Block, TextLine, TextSpan, BoundingBox, DocSourceRef
        from datetime import datetime
        
        # 创建测试spans，包含各种占位符字符
        test_spans = [
            TextSpan(
                text="Hello\u3000World",  # 全角空格
                bbox=BoundingBox(x0=0, y0=0, x1=100, y1=20),
                font="Arial",
                size=12.0
            ),
            TextSpan(
                text="Test\u00A0String",  # 不间断空格
                bbox=BoundingBox(x0=0, y0=20, x1=100, y1=40),
                font="Arial",
                size=12.0
            ),
            TextSpan(
                text="Sample\u200BText",  # 零宽空格
                bbox=BoundingBox(x0=0, y0=40, x1=100, y1=60),
                font="Arial",
                size=12.0
            ),
            TextSpan(
                text="Normal\u2028Text",  # 行分隔符
                bbox=BoundingBox(x0=0, y0=60, x1=100, y1=80),
                font="Arial",
                size=12.0
            )
        ]
        
        # 创建测试行
        test_line = TextLine(
            bbox=BoundingBox(x0=0, y0=0, x1=100, y1=80),
            spans=test_spans
        )
        
        # 创建测试块
        test_block = Block(
            id="test_block",
            kind="text",
            bbox=BoundingBox(x0=0, y0=0, x1=100, y1=80),
            lines=[test_line]
        )
        
        # 创建测试页面
        test_page = Page(
            index=1,
            width=100,
            height=100,
            rotation=0,
            blocks=[test_block]
        )
        
        # 创建测试文档
        test_document = Document(
            source=DocSourceRef(file="test.pdf", page=None, slide=None, block_ids=None),
            pages=[test_page],
            extracted_at=datetime.utcnow().isoformat(),
            engine="test",
            engine_version="1.0"
        )
        
        print("   原始文本:")
        for i, span in enumerate(test_spans):
            print(f"     Span {i+1}: {repr(span.text)}")
        
        # 导入并调用过滤函数
        from geekaca.extractors.pdf_extractor import _filter_placeholder_characters
        
        # 执行过滤
        filtered_document = _filter_placeholder_characters(test_document)
        
        print("   过滤后文本:")
        for i, span in enumerate(filtered_document.pages[0].blocks[0].lines[0].spans):
            print(f"     Span {i+1}: {repr(span.text)}")
        
        # 验证过滤结果
        filtered_spans = filtered_document.pages[0].blocks[0].lines[0].spans
        
        # 检查全角空格是否被替换为半角空格
        self.assertIn("Hello World", filtered_spans[0].text, "全角空格应该被替换为半角空格")
        
        # 检查不间断空格是否被替换为半角空格
        self.assertIn("Test String", filtered_spans[1].text, "不间断空格应该被替换为半角空格")
        
        # 检查零宽空格是否被完全移除
        self.assertIn("SampleText", filtered_spans[2].text, "零宽空格应该被完全移除")
        
        # 检查行分隔符是否被替换为空格
        self.assertIn("Normal Text", filtered_spans[3].text, "行分隔符应该被替换为空格")
        
        # 验证没有原始占位符字符残留
        for span in filtered_spans:
            self.assertNotIn('\u3000', span.text, "不应该有全角空格残留")
            self.assertNotIn('\u00A0', span.text, "不应该有不间断空格残留")
            self.assertNotIn('\u200B', span.text, "不应该有零宽空格残留")
            self.assertNotIn('\u2028', span.text, "不应该有行分隔符残留")
        
        print("   ✅ 占位符字符过滤测试通过!")


if __name__ == "__main__":
    import unittest
    unittest.main(verbosity=2)
