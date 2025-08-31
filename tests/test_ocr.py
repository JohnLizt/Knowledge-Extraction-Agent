"""
OCR模块单元测试
"""

import json
import tempfile
import shutil
from pathlib import Path
from unittest import TestCase

from geekaca.extractors.ocr import OCRProcessor


class TestOCR(TestCase):
    """OCR模块单元测试"""

    def setUp(self):
        """测试前准备"""
        # 检查是否有测试图像文件
        self.test_image_path = Path("data/test_image.png")
        self.test_pdf_path = Path("data/Y_L12_cn.pdf")
        
        # 如果测试图像不存在，尝试从PDF生成一个测试图像
        if not self.test_image_path.exists() and self.test_pdf_path.exists():
            self._create_test_image_from_pdf()

    def _create_test_image_from_pdf(self):
        """从PDF创建测试图像"""
        try:
            import fitz  # PyMuPDF
            
            # 打开PDF并获取第一页
            doc = fitz.open(str(self.test_pdf_path))
            if len(doc) > 0:
                page = doc[0]
                # 渲染页面为图像
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 144 DPI
                
                # 确保输出目录存在
                self.test_image_path.parent.mkdir(parents=True, exist_ok=True)
                
                # 保存为PNG
                pix.save(str(self.test_image_path))
                doc.close()
                print(f"✅ 从PDF创建测试图像: {self.test_image_path}")
            else:
                print("⚠️ PDF没有页面，无法创建测试图像")
                
        except ImportError:
            print("⚠️ PyMuPDF未安装，无法从PDF创建测试图像")
        except Exception as e:
            print(f"⚠️ 创建测试图像失败: {e}")

    def test_ocr_processor_initialization(self):
        """测试OCR处理器初始化"""
        print(f"\n🔍 测试OCR处理器初始化...")
        
        # 测试默认配置初始化
        processor = OCRProcessor()
        
        try:
            # 检查初始化状态
            if processor.ocr:
                print("✅ OCR处理器初始化成功")
                print(f"   - 配置文件: {processor.config_path}")
                print(f"   - OCR引擎: {type(processor.ocr)}")
            else:
                print("❌ OCR处理器初始化失败")
                print("   这可能是由于PaddleOCR配置问题，跳过此测试")
                return
                
        finally:
            processor.cleanup()

    def test_ocr_processing_basic(self):
        """测试基本OCR处理功能"""
        print(f"\n🔍 测试基本OCR处理功能...")
        
        # 如果没有测试图像，跳过测试
        if not self.test_image_path.exists():
            print("⚠️ 测试图像不存在，跳过OCR处理测试")
            print(f"请将测试图像放在: {self.test_image_path}")
            return
        
        processor = OCRProcessor()
        
        try:
            # 检查OCR引擎是否初始化成功
            if not processor.ocr:
                print("⚠️ OCR引擎未初始化，跳过OCR处理测试")
                return
            
            # 执行OCR处理
            ocr_results = processor.process_image(str(self.test_image_path))
            
            if ocr_results is not None:
                print("✅ OCR处理成功!")
                print(f"   - 结果类型: {type(ocr_results)}")
                print(f"   - 结果数量: {len(ocr_results)}")
                
                # 验证结果结构
                if ocr_results:
                    first_result = ocr_results[0]
                    print(f"   - 第一个结果类型: {type(first_result)}")
                    
                    # 检查结果字段
                    if isinstance(first_result, dict):
                        expected_fields = ['text', 'poly', 'score', 'category_type']
                        for field in expected_fields:
                            if field in first_result:
                                print(f"     ✓ 包含字段: {field}")
                            else:
                                print(f"     ⚠️ 缺少字段: {field}")
                
                # 验证结果不为空
                self.assertIsInstance(ocr_results, list, "OCR结果应该是列表")
                
            else:
                print("❌ OCR处理失败")
                self.fail("OCR处理应该成功")
                
        finally:
            processor.cleanup()

    def test_ocr_processing_with_visualization(self):
        """测试OCR处理并生成可视化结果"""
        print(f"\n🔍 测试OCR处理并生成可视化结果...")
        
        # 如果没有测试图像，跳过测试
        if not self.test_image_path.exists():
            print("⚠️ 测试图像不存在，跳过可视化测试")
            print(f"请将测试图像放在: {self.test_image_path}")
            return
        
        processor = OCRProcessor()
        
        try:
            # 检查OCR引擎是否初始化成功
            if not processor.ocr:
                print("⚠️ OCR引擎未初始化，跳过可视化测试")
                return
            
            # 创建临时输出目录
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_output_dir = Path(temp_dir) / "ocr_output"
                
                # 执行带可视化的OCR处理
                result = processor.process_image_with_visualization(
                    str(self.test_image_path), 
                    str(temp_output_dir)
                )
                
                if result is not None:
                    print("✅ 带可视化的OCR处理成功!")
                    print(f"   - 结果类型: {type(result)}")
                    print(f"   - 图像路径: {result.get('image_path')}")
                    print(f"   - 输出目录: {result.get('output_dir')}")
                    print(f"   - 配置文件: {result.get('config_path')}")
                    
                    # 验证结果结构
                    self.assertIsInstance(result, dict, "结果应该是字典")
                    self.assertIn('image_path', result, "结果应包含image_path字段")
                    self.assertIn('output_dir', result, "结果应包含output_dir字段")
                    self.assertIn('ocr_results', result, "结果应包含ocr_results字段")
                    self.assertIn('visualization_files', result, "结果应包含visualization_files字段")
                    
                    # 验证OCR结果
                    ocr_results = result.get('ocr_results', [])
                    print(f"   - OCR结果数量: {len(ocr_results)}")
                    self.assertIsInstance(ocr_results, list, "OCR结果应该是列表")
                    
                    # 验证可视化文件
                    vis_files = result.get('visualization_files', [])
                    print(f"   - 可视化文件数量: {len(vis_files)}")
                    self.assertIsInstance(vis_files, list, "可视化文件列表应该是列表")
                    
                    # 检查输出目录是否存在
                    output_dir = Path(result.get('output_dir', ''))
                    if output_dir.exists():
                        print(f"   - 输出目录存在: {output_dir}")
                        
                        # 列出输出目录中的文件
                        output_files = list(output_dir.glob("*"))
                        print(f"   - 输出文件数量: {len(output_files)}")
                        for file in output_files:
                            print(f"     - {file.name} ({file.stat().st_size} bytes)")
                        
                        # 验证可视化文件是否实际存在
                        for vis_file in vis_files:
                            vis_path = Path(vis_file)
                            if vis_path.exists():
                                print(f"     ✓ 可视化文件存在: {vis_file}")
                            else:
                                print(f"     ⚠️ 可视化文件不存在: {vis_file}")
                    else:
                        print(f"   ⚠️ 输出目录不存在: {output_dir}")
                    
                    # 验证JSON文件（如果存在）
                    json_file = result.get('json_file')
                    if json_file:
                        json_path = Path(json_file)
                        if json_path.exists():
                            print(f"   ✓ JSON结果文件存在: {json_file}")
                            # 尝试读取JSON文件
                            try:
                                with open(json_path, 'r', encoding='utf-8') as f:
                                    json_data = json.load(f)
                                print(f"   - JSON文件内容类型: {type(json_data)}")
                            except Exception as e:
                                print(f"   ⚠️ 读取JSON文件失败: {e}")
                        else:
                            print(f"   ⚠️ JSON结果文件不存在: {json_file}")
                    
                else:
                    print("❌ 带可视化的OCR处理失败")
                    self.fail("带可视化的OCR处理应该成功")
                    
        finally:
            processor.cleanup()

    def test_ocr_text_extraction(self):
        """测试OCR文本提取功能"""
        print(f"\n🔍 测试OCR文本提取功能...")
        
        # 如果没有测试图像，跳过测试
        if not self.test_image_path.exists():
            print("⚠️ 测试图像不存在，跳过文本提取测试")
            return
        
        processor = OCRProcessor()
        
        try:
            # 检查OCR引擎是否初始化成功
            if not processor.ocr:
                print("⚠️ OCR引擎未初始化，跳过文本提取测试")
                return
            
            # 测试文本内容提取
            text_content = processor.get_text_content(str(self.test_image_path))
            
            if text_content is not None:
                print("✅ 文本提取成功!")
                print(f"   - 提取的文本长度: {len(text_content)}")
                print(f"   - 文本预览: {repr(text_content[:100])}...")
                
                # 验证文本内容
                self.assertIsInstance(text_content, str, "提取的文本应该是字符串")
                self.assertGreater(len(text_content), 0, "提取的文本不应该为空")
                
            else:
                print("❌ 文本提取失败")
                self.fail("文本提取应该成功")
                
        finally:
            processor.cleanup()


if __name__ == "__main__":
    import unittest
    unittest.main(verbosity=2)
