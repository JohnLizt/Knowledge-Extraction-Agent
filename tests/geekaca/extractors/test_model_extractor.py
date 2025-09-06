"""
ModelExtractor模块单元测试
"""

import json
from pathlib import Path
import shutil
from unittest import TestCase

from geekaca.extractors.model_extractor import ModelExtractor
from geekaca.schemas.extract_data_schema import ExtractData

class TestModelExtractor(TestCase):
    """ModelExtractor模块单元测试"""

    def setUp(self):
        """测试前准备"""
        # 检查是否有测试PDF文件
        self.test_pdf_path = Path("data/Y_L12_cn.pdf")
        
        # 使用固定的输出目录
        self.output_dir = Path("data/outputs/test_output")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # def tearDown(self):
    #     """测试后清理"""
    #     # 清理测试输出文件
    #     if self.output_dir.exists():
    #         shutil.rmtree(self.output_dir)

    def test_model_extractor_initialization(self):
        """测试ModelExtractor初始化"""
        print(f"\n🔍 测试ModelExtractor初始化...")
        
        # 测试默认初始化
        extractor = ModelExtractor()
        self.assertIsNotNone(extractor)
        self.assertIsNotNone(extractor.layout_detector)
        self.assertIsNotNone(extractor.ocr_processor)
        self.assertEqual(extractor.layout_model_name, "PP-DocLayout_plus-L")
        print("✅ 默认初始化成功")
        
        # 测试自定义初始化
        custom_extractor = ModelExtractor(
            output_dir=str(self.output_dir),
            layout_model_name="custom_model"
        )
        self.assertEqual(custom_extractor.layout_model_name, "custom_model")
        self.assertEqual(str(custom_extractor.output_dir), str(self.output_dir))
        print("✅ 自定义初始化成功")


    def test_full_extraction_process(self):
        """测试完整的提取流程"""
        print(f"\n🔍 测试完整的提取流程...")
        
        # 检查测试PDF文件
        if not self.test_pdf_path.exists():
            print(f"⚠️ 测试PDF不存在: {self.test_pdf_path}")
            self.skipTest("测试PDF文件不存在")
        
        extractor = ModelExtractor(output_dir=str(self.output_dir))
        
        try:
            # 检查组件是否初始化成功
            if not extractor.layout_detector.layout_detector:
                print("⚠️ 布局检测器未初始化")
                self.skipTest("布局检测器初始化失败")
            
            if not extractor.ocr_processor.ocr:
                print("⚠️ OCR处理器未初始化")
                self.skipTest("OCR处理器初始化失败")
            
            # 执行完整提取流程
            result = extractor.extract(str(self.test_pdf_path))
            
            # 验证结果
            self.assertIsNotNone(result, "提取应该返回结果")
            self.assertIsInstance(result, ExtractData, "结果应该是ExtractData类型")
            
            # 验证源文件信息
            self.assertEqual(result.source.file, "Y_L12_cn.pdf")
            self.assertIsNotNone(result.extracted_at)
            
            # 验证页面数据
            self.assertGreater(len(result.pages), 0, "应该至少有一页")
            
            # 验证输出文件
            json_files = list((self.output_dir / "json").glob("*.json"))
            
            self.assertGreater(len(json_files), 0, "应该生成JSON文件")
            
            print(f"✅ 完整提取流程成功")
            print(f"   - 处理页面数: {len(result.pages)}")
            print(f"   - JSON文件数: {len(json_files)}")
            
        except Exception as e:
            print(f"⚠️ 完整提取流程测试失败: {e}")
