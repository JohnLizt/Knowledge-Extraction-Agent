
from abc import ABC, abstractmethod
from typing import Optional

from geekaca.schemas.extract_data_schema import ExtractData


class Extractor(ABC):
    """Extractor抽象基类"""
    
    def __init__(self, **kwargs):
        """
        初始化Extractor
        """
        self.config = kwargs
        
    @abstractmethod
    def extract(self, pdf_path: str, **kwargs) -> Optional[ExtractData]:
        """
        提取PDF数据
        """
        pass