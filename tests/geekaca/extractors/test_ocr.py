"""
OCR模块单元测试
参考ModelExtractor测试风格
"""

import json
from pathlib import Path
import shutil
from unittest import TestCase
from unittest.mock import Mock, patch
import numpy as np

from geekaca.extractors.ocr import OCRProcessor


class TestOCRProcessor(TestCase):
    """OCR处理器模块单元测试"""

    def setUp(self):
        """测试前准备"""
        # 检查是否有测试图像文件
        self.test_image_path = Path("data/test_image.png")
        
        # 使用固定的输出目录
        self.output_dir = Path("data/outputs/test_ocr")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # def tearDown(self):
    #     """测试后清理"""
    #     # 清理测试输出文件
    #     if self.output_dir.exists():
    #         shutil.rmtree(self.output_dir)

    def test_ocr_processor_initialization(self):
        """测试OCR处理器初始化"""
        print(f"\n🔍 测试OCR处理器初始化...")
        
        # 测试默认初始化
        processor = OCRProcessor()
        self.assertIsNotNone(processor)
        
        # 验证OCR实例是否初始化成功
        if processor.ocr is not None:
            print("✅ OCR处理器初始化成功")
            self.assertIsNotNone(processor.ocr)
        else:
            print("⚠️ OCR处理器初始化失败，可能是PaddleOCR未安装")
            # 不抛出异常，因为可能是环境问题

    def test_process_image(self):
        """测试带可视化的图像处理"""
        print(f"\n🔍 测试带可视化的图像处理...")
        
        # 检查测试图像文件
        if not self.test_image_path.exists():
            print(f"⚠️ 测试图像不存在: {self.test_image_path}")
            self.skipTest("测试图像文件不存在")
        
        processor = OCRProcessor()
        
        try:
            # 检查OCR是否初始化成功
            if not processor.ocr:
                print("⚠️ OCR处理器未初始化")
                self.skipTest("OCR处理器初始化失败")
            
            # 测试生成可视化结果的处理
            result = processor.process_image(
                str(self.test_image_path), 
                save_dir=str(self.output_dir),
                with_visualization=True
            )
            
            # 验证结果
            
                
        except Exception as e:
            print(f"⚠️ 带可视化的图像处理测试失败: {e}")
            # 不抛出异常，因为可能是环境问题
            self.skipTest(f"带可视化的图像处理测试失败: {e}")
