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
    
    def __init__(self, model_name: str = "PP-DocLayout_plus-L"):
        """
        初始化布局检测器
        
        Args:
            model_name: PaddleOCR布局检测模型名称
        """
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
            
            for i, res in enumerate(output):
                # 保存可视化图像
                vis_path = Path(output_dir) / f"layout_vis_{i+1}.png"
                res.save_to_img(save_path=str(vis_path))
                
                # 保存JSON结果
                json_path = Path(output_dir) / f"layout_result_{i+1}.json"
                res.save_to_json(save_path=str(json_path))
                
                results.append({
                    'result_index': i + 1,
                    'output_dir': str(output_dir),
                    'visualization_file': str(vis_path),
                    'json_file': str(json_path),
                })
            
            return {
                'results': results,
                'output_path': output_dir,
                'pdf_path': pdf_path,
                'model_name': self.model_name,
                'total_results': len(output)
            }
            
        except Exception as e:
            print(f"Warning: PDF layout detection failed: {e}")
            return None
    
