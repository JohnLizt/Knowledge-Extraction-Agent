"""
OCR模块
支持图像文件的OCR识别功能
"""

import os
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List, Union
from PIL import Image
import numpy as np
from paddleocr import PaddleOCR


class OCRProcessor:
    """OCR处理器类"""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化OCR处理器
        
        Args:
            config_path: 配置文件路径，如果为None则使用默认配置
        """
        self.config_path = config_path
        self.ocr = None
        self._initialize_paddle_ocr()
    
    def _initialize_paddle_ocr(self):
        """初始化PaddleOCR"""
        try:
            # 初始化PaddleOCR，使用与参考代码相同的配置
            self.ocr = PaddleOCR(
                use_doc_orientation_classify=False, 
                use_doc_unwarping=False, 
                use_textline_orientation=False
            )
            print("✅ PaddleOCR initialized successfully")
            
        except Exception as e:
            print(f"Warning: Failed to initialize PaddleOCR: {e}")
    
    def process_image(self, image_path: str) -> Optional[List[Dict[str, Any]]]:
        """
        处理图像文件的OCR识别
        
        Args:
            image_path: 图像文件路径
            
        Returns:
            OCR识别结果列表，如果失败则返回None
        """
        if not self.ocr:
            print("Warning: PaddleOCR not initialized")
            return None
        
        try:
            # 检查文件是否存在
            if not Path(image_path).exists():
                print(f"Warning: Image file not found: {image_path}")
                return None
            
            # 使用PaddleOCR处理图像
            result = self.ocr.predict(image_path)
            
            # 转换PaddleOCR结果为标准格式
            ocr_results = []
            for res in result:
                # 新版本PaddleOCR返回字典格式，包含rec_texts, rec_scores, rec_polys等
                if isinstance(res, dict) and 'rec_texts' in res:
                    texts = res.get('rec_texts', [])
                    scores = res.get('rec_scores', [])
                    polys = res.get('rec_polys', [])
                    
                    for i, text in enumerate(texts):
                        if i < len(scores) and i < len(polys):
                            ocr_results.append({
                                'text': text,
                                'poly': polys[i].tolist() if hasattr(polys[i], 'tolist') else polys[i],
                                'score': float(scores[i]),
                                'category_type': 'text'
                            })
            
            return ocr_results
            
        except Exception as e:
            print(f"Warning: OCR processing failed: {e}")
            return None
    
    def process_image_with_visualization(self, image_path: str, save_dir: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        处理图像文件的OCR识别，并生成可视化结果
        
        Args:
            image_path: 图像文件路径
            save_dir: 保存目录，如果为None则使用默认目录
            
        Returns:
            包含OCR结果和可视化信息的字典，如果失败则返回None
        """
        if not self.ocr:
            print("Warning: PaddleOCR not initialized")
            return None
        
        try:
            # 检查文件是否存在
            if not Path(image_path).exists():
                print(f"Warning: Image file not found: {image_path}")
                return None
            
            # 确定输出目录
            if save_dir is None:
                save_dir = 'outputs/ocr'
            
            # 确保输出目录存在
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            
            # 使用PaddleOCR处理图像
            result = self.ocr.predict(image_path)
            
            # 构建返回结果
            response = {
                'image_path': image_path,
                'output_dir': save_dir,
                'config_path': str(self.config_path) if self.config_path else None,
                'ocr_results': [],
                'visualization_files': []
            }
            
            # 转换OCR结果
            ocr_results = []
            for res in result:
                # 新版本PaddleOCR返回字典格式
                if isinstance(res, dict) and 'rec_texts' in res:
                    texts = res.get('rec_texts', [])
                    scores = res.get('rec_scores', [])
                    polys = res.get('rec_polys', [])
                    
                    for i, text in enumerate(texts):
                        if i < len(scores) and i < len(polys):
                            ocr_results.append({
                                'text': text,
                                'poly': polys[i].tolist() if hasattr(polys[i], 'tolist') else polys[i],
                                'score': float(scores[i]),
                                'category_type': 'text'
                            })
            
            response['ocr_results'] = ocr_results
            
            # 保存可视化结果
            for i, res in enumerate(result):
                # 保存图像可视化
                vis_file = Path(save_dir) / f"{Path(image_path).stem}_vis_{i}.png"
                res.save_to_img(str(vis_file))
                if vis_file.exists():
                    response['visualization_files'].append(str(vis_file))
                
                # 保存JSON结果
                json_file = Path(save_dir) / f"{Path(image_path).stem}_result_{i}.json"
                res.save_to_json(str(json_file))
                if json_file.exists():
                    response['json_file'] = str(json_file)
            
            return response
            
        except Exception as e:
            print(f"Warning: OCR processing with visualization failed: {e}")
            return None
    
    def _get_config(self) -> Dict[str, Any]:
        """获取配置信息"""
        # 由于不再使用PDF-Extract-Kit，返回基本配置
        return {
            'outputs': 'outputs/ocr',
            'ocr_engine': 'paddleocr'
        }
    
    def get_text_content(self, image_path: str) -> Optional[str]:
        """
        获取图像中的文本内容（简化版本）
        
        Args:
            image_path: 图像文件路径
            
        Returns:
            提取的文本内容，如果失败则返回None
        """
        ocr_results = self.process_image(image_path)
        if not ocr_results:
            return None
        
        # 提取所有文本内容
        text_lines = []
        for result in ocr_results:
            if 'text' in result and result['text']:
                text_lines.append(result['text'])
        
        return '\n'.join(text_lines)
    
    def get_text_with_bbox(self, image_path: str) -> Optional[List[Dict[str, Any]]]:
        """
        获取图像中的文本及其边界框信息
        
        Args:
            image_path: 图像文件路径
            
        Returns:
            包含文本和边界框信息的列表，如果失败则返回None
        """
        ocr_results = self.process_image(image_path)
        if not ocr_results:
            return None
        
        # 提取文本和边界框信息
        text_bbox_list = []
        for result in ocr_results:
            if 'text' in result and 'poly' in result:
                text_bbox_list.append({
                    'text': result['text'],
                    'bbox': result['poly'],
                    'score': result.get('score', 0.0),
                    'category_type': result.get('category_type', 'text')
                })
        
        return text_bbox_list
    
    def cleanup(self):
        """清理资源"""
        # PaddleOCR不需要特殊的清理操作
        pass
