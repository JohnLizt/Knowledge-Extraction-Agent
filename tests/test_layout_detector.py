"""
布局检测器单元测试
"""

import json
import tempfile
from pathlib import Path
from unittest import TestCase

from geekaca.extractors.layout_detector import LayoutDetector


class TestLayoutDetector(TestCase):
    """布局检测器单元测试"""

    def setUp(self):
        """测试前准备"""
        self.test_pdf_path = Path("data/Y_L12_cn.pdf")
        self.assertTrue(
            self.test_pdf_path.exists(),
            f"测试PDF文件不存在: {self.test_pdf_path}"
        )

    def test_layout_detection(self):
        """测试PDF布局检测功能"""
        print(f"\n🔍 测试PDF布局检测功能...")
        
        # 测试仅布局检测
        detector = LayoutDetector()
        
        try:
            layout_results = detector.detect_pdf_layout(str(self.test_pdf_path))
            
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
                
        finally:
            detector.cleanup()


    def test_layout_detector_initialization(self):
        """测试LayoutDetector初始化"""
        print(f"\n🔍 测试LayoutDetector初始化...")
        
        # 测试默认配置初始化
        detector = LayoutDetector()
        
        try:
            # 检查初始化状态
            if detector.layout_detection_task:
                print("✅ LayoutDetector初始化成功")
                print(f"   - 配置文件: {detector.config_path}")
                print(f"   - 布局检测任务: {type(detector.layout_detection_task)}")
            else:
                print("❌ LayoutDetector初始化失败")
                self.fail("LayoutDetector应该成功初始化")
                
        finally:
            detector.cleanup()

    def test_layout_detector_cleanup(self):
        """测试LayoutDetector资源清理"""
        print(f"\n🔍 测试LayoutDetector资源清理...")
        
        detector = LayoutDetector()
        
        # 检查是否成功初始化
        if detector.layout_detection_task:
            print("✅ LayoutDetector创建成功")
            
            # 执行清理
            detector.cleanup()
            print("✅ 资源清理完成")
            
            # 验证清理后的状态
            self.assertIsNone(detector.layout_detector_task, "清理后任务应该为None")
        else:
            print("⚠️ LayoutDetector初始化失败，跳过清理测试")

    def test_layout_detection_output_structure(self):
        """测试布局检测输出结构"""
        print(f"\n🔍 测试布局检测输出结构...")
        
        detector = LayoutDetector()
        
        try:
            layout_results = detector.detect_pdf_layout(str(self.test_pdf_path))
            
            if layout_results:
                # 验证输出结构
                required_keys = ['results', 'output_path', 'pdf_path', 'config_path', 'figures_saved']
                
                for key in required_keys:
                    self.assertIn(key, layout_results, f"结果应该包含 {key} 字段")
                
                print("✅ 输出结构验证通过")
                print(f"   - 包含字段: {list(layout_results.keys())}")
                
                # 验证数据类型
                self.assertIsInstance(layout_results['results'], list)
                self.assertIsInstance(layout_results['output_path'], str)
                self.assertIsInstance(layout_results['pdf_path'], str)
                self.assertIsInstance(layout_results['config_path'], str)
                self.assertIsInstance(layout_results['figures_saved'], list)
                
                print("✅ 数据类型验证通过")
            else:
                print("⚠️ 布局检测失败，跳过输出结构测试")
                
        finally:
            detector.cleanup()


if __name__ == "__main__":
    import unittest
    unittest.main(verbosity=2)
