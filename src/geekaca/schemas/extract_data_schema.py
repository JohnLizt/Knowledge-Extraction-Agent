from __future__ import annotations
from typing import List, Optional
from pydantic import BaseModel, Field

class SourceRef(BaseModel):
    file: str = Field(..., description="Source filename")

class Page(BaseModel):
    index: int = Field(..., description="1-based page index")
    boxes: List[Box]

class Box(BaseModel):
    cls_id: int
    label: str
    score: float
    coordinate: List[float]
    text: Optional[str] = None
    image_data: Optional[bytes] = None

class ExtractData(BaseModel):
    source: SourceRef
    pages: List[Page]
    extracted_at: str