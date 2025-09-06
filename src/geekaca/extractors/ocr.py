"""
OCR模块
支持图像文件的OCR识别功能
"""

import json
import os
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List, Union
from PIL import Image
import numpy as np
from paddleocr import PaddleOCR


class OCRProcessor:
    """OCR处理器类"""
    
    def __init__(self):
        """
        初始化OCR处理器
        """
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
    
    def process_image(self, image_path: str, save_dir: Optional[str] = 'data/outputs/ocr', 
                     with_visualization: bool = True) -> Optional[List[Dict[str, Any]]]:
        """
        处理图像文件的OCR识别
        
        Args:
            image_path: 图像文件路径
            save_dir: 保存目录，如果为None且需要可视化则使用默认目录
            with_visualization: 是否生成可视化结果，默认为True
            
        Returns:
            OCR结果列表, 如果失败则返回None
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
            
            # 需要可视化
            if with_visualization:
                
                # 确保输出目录存在
                Path(save_dir).mkdir(parents=True, exist_ok=True)
                
                result = result[0] # paddleOCR输出为列表，只有一个元素
                # 保存图像可视化 - 使用目录路径，让PaddleOCR自动命名
                vis_dir = Path(save_dir) / f"{Path(image_path).stem}_vis"
                vis_dir.mkdir(parents=True, exist_ok=True)
                result.save_to_img(str(vis_dir))  # 传入目录路径
            
                # 保存JSON结果
                json_file = Path(save_dir) / f"{Path(image_path).stem}_result.json"
                # result.save_to_json(str(json_file))
                with open(json_file, 'w', encoding='utf-8') as f:
                    json.dump(ocr_results, f, ensure_ascii=False, indent=2)
            
            return ocr_results
            
        except Exception as e:
            print(f"Error: OCR processing failed: {e}")
            return None
    
    
    def get_text_content(self, image_path: str) -> Optional[str]:
        """
        获取图像中的文本内容（简化版本）
        
        Args:
            image_path: 图像文件路径
            
        Returns:
            提取的文本内容，如果失败则返回None
        """
        ocr_results = self.process_image(image_path, with_visualization=False)
        if not ocr_results:
            return None
        
        # 提取所有文本内容
        text_lines = []
        for result in ocr_results:
            if 'text' in result and result['text']:
                text_lines.append(result['text'])
        
        return '\n'.join(text_lines)
    
    