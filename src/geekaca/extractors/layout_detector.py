"""
布局检测器模块
支持PDF和图像文件的布局检测功能
"""

import os
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List, Union
import fitz  # PyMuPDF
from PIL import Image
import numpy as np


class LayoutDetector:
    """布局检测器类"""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化布局检测器
        
        Args:
            config_path: 配置文件路径，如果为None则使用默认配置
        """
        self.config_path = config_path
        self.pdf_extract_kit_path = None
        self.layout_detection_task = None
        self._initialize_pdf_extract_kit()
    
    def _initialize_pdf_extract_kit(self):
        """初始化PDF-Extract-Kit"""
        try:
            # 添加PDF-Extract-Kit到Python路径
            self.pdf_extract_kit_path = Path(__file__).parent.parent.parent.parent / "third_party" / "PDF-Extract-Kit-main"
            if not self.pdf_extract_kit_path.exists():
                print(f"Warning: PDF-Extract-Kit not found at {self.pdf_extract_kit_path}")
                return
            
            sys.path.insert(0, str(self.pdf_extract_kit_path))
            
            # 导入必要的模块
            from pdf_extract_kit.utils.config_loader import load_config, initialize_tasks_and_models
            
            # 确保模型被正确导入和注册
            import pdf_extract_kit.tasks.layout_detection.models.yolo
            
            # 如果没有提供配置文件，使用默认配置
            if self.config_path is None:
                self.config_path = self.pdf_extract_kit_path / "configs" / "layout_detection_geekaca.yaml"
            
            if not Path(self.config_path).exists():
                print(f"Warning: Config file not found at {self.config_path}")
                return
            
            # 加载配置
            config = load_config(str(self.config_path))
            if config is None:
                print("Warning: Failed to load config")
                return
            
            # 初始化任务和模型
            task_instances = initialize_tasks_and_models(config)
            
            # 获取布局检测任务实例
            self.layout_detection_task = task_instances.get('layout_detection')
            if self.layout_detection_task is None:
                print("Warning: layout_detection task not found in config")
                return
            
            print("✅ PDF-Extract-Kit initialized successfully")
            
        except ImportError as e:
            print(f"Warning: Failed to import PDF-Extract-Kit modules: {e}")
        except Exception as e:
            print(f"Warning: Failed to initialize PDF-Extract-Kit: {e}")
    
    def detect_pdf_layout(self, pdf_path: str) -> Optional[Dict[str, Any]]:
        """
        检测PDF文件的布局
        
        Args:
            pdf_path: PDF文件路径
            
        Returns:
            布局检测结果字典，如果失败则返回None
        """
        if not self.layout_detection_task:
            print("Warning: Layout detection task not initialized")
            return None
        
        try:
            # 从参数获取输入路径，参考layout_detection.py的实现
            input_data = os.path.abspath(pdf_path)  # 转换为绝对路径
            result_path = self._get_config().get('outputs', 'outputs/layout_detection')
            
            # 调用布局检测，完全基于config
            detection_results = self.layout_detection_task.predict_pdfs(input_data, result_path)
            
            # 遍历detection_results并保存figure类型图片
            figures_saved = self._save_figure_images(pdf_path, detection_results)
            
            return {
                'results': detection_results,
                'output_path': result_path,
                'pdf_path': pdf_path,
                'config_path': str(self.config_path),
                'figures_saved': figures_saved
            }
            
        except Exception as e:
            print(f"Warning: PDF layout detection failed: {e}")
            return None
    
    def _get_config(self) -> Dict[str, Any]:
        """获取配置信息"""
        try:
            from pdf_extract_kit.utils.config_loader import load_config
            return load_config(str(self.config_path)) or {}
        except:
            return {}
    
    def _save_figure_images(self, pdf_path: str, detection_results: List) -> List[Dict[str, Any]]:
        """
        从PDF检测结果中保存figure类型图片
        
        Args:
            pdf_path: PDF文件路径
            detection_results: 检测结果列表
            
        Returns:
            保存的figure图片信息列表
        """
        figures_saved = []
        
        if not detection_results:
            return figures_saved
        
        try:
            # 创建figures输出目录
            figures_dir = Path("data/outputs/figures")
            figures_dir.mkdir(parents=True, exist_ok=True)
            
            print(f"正在保存figure类型图片到: {figures_dir}")
            
            # 重新打开PDF以获取页面图片
            doc = fitz.open(pdf_path)
            
            for i, result in enumerate(detection_results):
                if hasattr(result, 'boxes') and hasattr(result.boxes, 'xyxy') and hasattr(result.boxes, 'cls'):
                    boxes = result.boxes.xyxy
                    classes = result.boxes.cls
                    scores = result.boxes.conf
                    
                    # 检查是否有figure类型（根据YOLO模型的类别映射，figure通常是类别3）
                    figure_indices = []
                    for j, cls in enumerate(classes):
                        if int(cls) == 3:  # figure类别
                            figure_indices.append(j)
                    
                    if figure_indices:
                        print(f"  第{i+1}页发现 {len(figure_indices)} 个figure对象")
                        
                        # 获取当前页面的图片 - 使用144 DPI以匹配YOLO模型的训练
                        page = doc[i]
                        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 144 DPI = 72 * 2
                        
                        # 保存每个figure的图片
                        for j, idx in enumerate(figure_indices):
                            bbox = boxes[idx]
                            score = scores[idx]
                            
                            # 转换为整数坐标
                            x1, y1, x2, y2 = [int(coord) for coord in bbox]
                            
                            # 裁剪图片区域
                            try:
                                # 将Pixmap转换为PIL Image
                                img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                                    pix.height, pix.width, pix.n
                                )
                                
                                if pix.n == 4:  # RGBA
                                    pil_img = Image.fromarray(img_array, 'RGBA')
                                    pil_img = pil_img.convert('RGB')
                                else:  # RGB
                                    pil_img = Image.fromarray(img_array, 'RGB')
                                
                                # 裁剪figure区域
                                cropped_img = pil_img.crop((x1, y1, x2, y2))
                                
                                # 生成figure文件名
                                figure_filename = f"figure_page_{i+1:02d}_{j+1:02d}_score_{score:.3f}.png"
                                figure_path = figures_dir / figure_filename
                                
                                # 保存图片
                                cropped_img.save(figure_path, 'PNG')
                                
                                figures_saved.append({
                                    'page': i+1,
                                    'figure': j+1,
                                    'score': float(score),
                                    'bbox': bbox.tolist(),
                                    'file': str(figure_path)
                                })
                                
                                print(f"    保存figure {j+1}: {figure_filename}")
                                
                            except Exception as e:
                                print(f"    保存figure {j+1}失败: {e}")
            
            doc.close()
            print(f"总共保存了 {len(figures_saved)} 个figure图片")
            
        except Exception as e:
            print(f"Warning: 保存figure图片时出错: {e}")
        
        return figures_saved
  
    
    def cleanup(self):
        """清理资源"""
        if self.pdf_extract_kit_path and str(self.pdf_extract_kit_path) in sys.path:
            sys.path.remove(str(self.pdf_extract_kit_path))

