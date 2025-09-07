import json
from pathlib import Path


def load_extract_data_from_json(json_file_path: Path):
        """
        从JSON文件加载提取数据
        
        Args:
            json_file_path: JSON文件路径
            
        Returns:
            ExtractData: 提取的数据对象
        """
        try:
            with open(json_file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 转换为ExtractData对象
            from geekaca.schemas.extract_data_schema import ExtractData, SourceRef, Page, Box
            
            # 构建SourceRef
            source_ref = SourceRef(file=data['source']['file'])
            
            # 构建Page列表
            pages = []
            for page_data in data['pages']:
                # 构建Box列表
                boxes = []
                for box_data in page_data['boxes']:
                    box = Box(
                        cls_id=box_data['cls_id'],
                        label=box_data['label'],
                        score=box_data['score'],
                        coordinate=box_data['coordinate'],
                        text=box_data.get('text', ''),
                        image_data=box_data.get('image_data')
                    )
                    boxes.append(box)
                
                # 构建Page
                page = Page(
                    index=page_data['index'],
                    boxes=boxes
                )
                pages.append(page)
            
            # 构建ExtractData
            extract_data = ExtractData(
                source=source_ref,
                pages=pages,
                extracted_at=data['extracted_at']
            )
            
            print(f"✅ 成功从JSON文件加载数据: {json_file_path}")
            return extract_data
            
        except Exception as e:
            print(f"❌ 从JSON文件加载数据失败: {e}")
            return None


