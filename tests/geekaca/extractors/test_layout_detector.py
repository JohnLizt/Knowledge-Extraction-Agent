"""
布局检测器核心功能单元测试
"""

import json
from pathlib import Path
from unittest import TestCase

from geekaca.extractors.layout_detector import LayoutDetector


class TestLayoutDetector(TestCase):
    """布局检测器核心功能单元测试"""

    def setUp(self):
        """测试前准备"""
        self.test_pdf_path = Path("data/Y_L12_cn.pdf")
        self.output_dir = Path("data/outputs/layout_detection")

    def test_core_pdf_layout_detection(self):
        """测试PDF布局检测核心功能"""
        print(f"\n🔍 测试PDF布局检测核心功能...")
        
        # 检查测试PDF文件
        if not self.test_pdf_path.exists():
            print(f"⚠️ 测试PDF不存在: {self.test_pdf_path}")
            self.skipTest("测试PDF文件不存在")
        
        # 确保输出目录存在
        self.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"✅ 输出目录: {self.output_dir}")
        
        # 创建布局检测器
        detector = LayoutDetector()
        
        try:
            # 检查检测器是否初始化成功
            if not detector.layout_detector:
                print("⚠️ 布局检测器未初始化")
                self.skipTest("布局检测器初始化失败")
            
            # 执行PDF布局检测
            result = detector.detect_pdf_layout(
                str(self.test_pdf_path), 
                str(self.output_dir)
            )
            
            # 验证基本结果
            self.assertIsNotNone(result, "布局检测应该返回结果")
            print("✅ PDF布局检测成功!")
            
            # 验证结果结构
            self.assertIsInstance(result, dict, "结果应该是字典")
            self.assertIn('pdf_path', result, "结果应包含pdf_path字段")
            self.assertIn('output_path', result, "结果应包含output_path字段")
            self.assertIn('results', result, "结果应包含results字段")
            self.assertIn('total_results', result, "结果应包含total_results字段")
            
            # 验证结果内容
            total_results = result.get('total_results', 0)
            self.assertGreater(total_results, 0, "应该有检测结果")
            print(f"   - 总结果数: {total_results}")
            
            # 验证输出文件
            results = result.get('results', [])
            self.assertEqual(len(results), total_results, "结果数量应该匹配")
            
            # 检查生成的文件
            output_files = list(self.output_dir.glob("*"))
            self.assertGreater(len(output_files), 0, "应该生成输出文件")
            print(f"   - 输出文件数量: {len(output_files)}")
            
            # 验证可视化文件
            vis_files = [f for f in output_files if f.name.startswith('layout_vis_')]
            self.assertEqual(len(vis_files), total_results, "可视化文件数量应该匹配结果数")
            
            # 验证JSON文件
            json_files = [f for f in output_files if f.name.startswith('layout_result_')]
            self.assertEqual(len(json_files), total_results, "JSON文件数量应该匹配结果数")
            
            # 验证第一个结果项
            if results:
                first_result = results[0]
                self.assertIn('result_index', first_result, "结果项应包含result_index")
                self.assertIn('visualization_file', first_result, "结果项应包含visualization_file")
                self.assertIn('json_file', first_result, "结果项应包含json_file")
                
                # 检查文件是否存在
                vis_file = Path(first_result['visualization_file'])
                json_file = Path(first_result['json_file'])
                
                self.assertTrue(vis_file.exists(), f"可视化文件应该存在: {vis_file}")
                self.assertTrue(json_file.exists(), f"JSON文件应该存在: {json_file}")
                
                print(f"   - 第一个结果项: {first_result['result_index']}")
                print(f"     - 可视化文件: {vis_file.name}")
                print(f"     - JSON文件: {json_file.name}")
            
            print("✅ 所有核心功能验证通过")
            
        finally:
            detector.cleanup()

    def test_layout_detector_initialization(self):
        """测试布局检测器初始化"""
        print(f"\n🔍 测试布局检测器初始化...")
        
        detector = LayoutDetector()
        
        try:
            # 验证初始化状态
            if detector.layout_detector:
                print("✅ 布局检测器初始化成功")
                self.assertIsNotNone(detector.model_name, "模型名称应该存在")
                print(f"   - 模型名称: {detector.model_name}")
            else:
                print("❌ 布局检测器初始化失败")
                self.fail("布局检测器应该初始化成功")
                
        finally:
            detector.cleanup()

    def test_error_handling(self):
        """测试错误处理"""
        print(f"\n🔍 测试错误处理...")
        
        detector = LayoutDetector()
        
        try:
            # 测试不存在的PDF文件
            non_existent_pdf = "non_existent_file.pdf"
            result = detector.detect_pdf_layout(non_existent_pdf)
            
            # 应该返回None而不是抛出异常
            self.assertIsNone(result, "处理不存在的文件应该返回None")
            print("✅ 错误处理正常")
            
        finally:
            detector.cleanup()


if __name__ == "__main__":
    import unittest
    unittest.main(verbosity=2)
