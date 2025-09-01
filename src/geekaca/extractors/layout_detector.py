"""
布局检测器模块
支持PDF文件的布局检测功能
使用PaddleOCR的LayoutDetection
"""

import os
import json
from pathlib import Path
from typing import Optional, Dict, Any, List
from paddleocr import LayoutDetection


class LayoutDetector:
    """布局检测器类"""
    
    def __init__(self, model_name: str = "PP-DocLayout_plus-L", config_path: Optional[str] = None):
        """
        初始化布局检测器
        
        Args:
            model_name: PaddleOCR布局检测模型名称
            config_path: 配置文件路径（保留兼容性，但不再使用）
        """
        self.config_path = config_path
        self.model_name = model_name
        self.layout_detector = None
        self._initialize_layout_detector()
    
    def _initialize_layout_detector(self):
        """初始化PaddleOCR布局检测器"""
        try:
            # 初始化布局检测模型
            self.layout_detector = LayoutDetection(model_name=self.model_name)
            print(f"✅ PaddleOCR LayoutDetection initialized successfully with model: {self.model_name}")
            
        except Exception as e:
            print(f"Warning: Failed to initialize PaddleOCR LayoutDetection: {e}")
    
    def detect_pdf_layout(self, pdf_path: str, output_dir: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        检测PDF文件的布局
        
        Args:
            pdf_path: PDF文件路径
            output_dir: 输出目录，如果为None则使用默认目录
            
        Returns:
            布局检测结果字典，如果失败则返回None
        """
        if not self.layout_detector:
            print("Warning: Layout detector not initialized")
            return None
        
        try:
            # 确定输出目录
            if output_dir is None:
                output_dir = "data/outputs/layout_detection"
            
            # 确保输出目录存在
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            
            # 直接使用layout_detector.predict处理PDF文件
            print(f"开始处理PDF文件: {pdf_path}")
            output = self.layout_detector.predict(
                pdf_path, 
                batch_size=1, 
                layout_nms=True
            )
            
            if not output:
                print("Warning: No layout detection results")
                return None
            
            # 保存结果
            results = []
            figures_saved = []
            
            for i, res in enumerate(output):
                # 保存可视化图像
                vis_path = Path(output_dir) / f"layout_vis_{i}.png"
                res.save_to_img(save_path=str(vis_path))
                
                # 保存JSON结果
                json_path = Path(output_dir) / f"layout_result_{i}.json"
                res.save_to_json(save_path=str(json_path))
                
                # 提取figure类型的内容
                page_figures = self._extract_figures_from_results(
                    res, pdf_path, i, output_dir
                )
                figures_saved.extend(page_figures)
                
                results.append({
                    'result_index': i + 1,
                    'output_dir': str(output_dir),
                    'visualization_file': str(vis_path),
                    'json_file': str(json_path),
                    'figures': page_figures
                })
            
            return {
                'results': results,
                'output_path': output_dir,
                'pdf_path': pdf_path,
                'model_name': self.model_name,
                'figures_saved': figures_saved,
                'total_results': len(output)
            }
            
        except Exception as e:
            print(f"Warning: PDF layout detection failed: {e}")
            return None
    
    def _extract_figures_from_results(self, res, pdf_path: str, result_index: int, 
                                    output_dir: str) -> List[Dict[str, Any]]:
        """
        从布局检测结果中提取figure类型的内容
        
        Args:
            res: 布局检测结果对象
            pdf_path: PDF文件路径
            result_index: 结果索引
            output_dir: 输出目录
            
        Returns:
            提取的figure信息列表
        """
        figures_saved = []
        
        try:
            # 创建figures输出目录
            figures_dir = Path(output_dir) / "figures"
            figures_dir.mkdir(parents=True, exist_ok=True)
            
            # 获取检测到的布局区域
            if hasattr(res, 'boxes') and hasattr(res.boxes, 'xyxy'):
                boxes = res.boxes.xyxy
                scores = res.boxes.conf
                classes = res.boxes.cls
                
                for j, (bbox, score, cls) in enumerate(zip(boxes, scores, classes)):
                    # 检查是否为figure类型（根据PaddleOCR的类别映射）
                    # 通常figure对应的类别ID需要根据具体模型确定
                    if int(cls) in [3, 4, 5]:  # 可能的figure类别ID
                        # 转换为整数坐标
                        x1, y1, x2, y2 = [int(coord) for coord in bbox]
                        
                        # 生成figure文件名
                        figure_filename = f"figure_result_{result_index + 1:02d}_{j + 1:02d}_score_{score:.3f}.png"
                        figure_path = figures_dir / figure_filename
                        
                        # 这里可以添加从PDF中提取对应区域的逻辑
                        # 由于直接处理PDF比较复杂，这里先保存边界框信息
                        figures_saved.append({
                            'result_index': result_index + 1,
                            'figure_index': j + 1,
                            'score': float(score),
                            'class_id': int(cls),
                            'bbox': bbox.tolist(),
                            'file': str(figure_path)
                        })
                        
                        print(f"  检测到figure: {figure_filename}")
            
            print(f"  结果{result_index + 1}提取了 {len(figures_saved)} 个figure")
            
        except Exception as e:
            print(f"Warning: 提取figure时出错: {e}")
        
        return figures_saved
    
    def _get_config(self) -> Dict[str, Any]:
        """获取配置信息"""
        return {
            'model_name': self.model_name,
            'outputs': 'data/outputs/layout_detection'
        }
    
    def cleanup(self):
        """清理资源"""
        # PaddleOCR不需要特殊的清理操作
        pass

