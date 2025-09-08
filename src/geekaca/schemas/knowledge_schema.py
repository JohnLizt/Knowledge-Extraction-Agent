from __future__ import annotations

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class SourceRef(BaseModel):
    file: str = Field(..., description="Source filename")
    page: Optional[int] = Field(None, description="Page number for PDFs")

class Image(BaseModel):
    data: str
    confidence: Optional[float] = None
    reason: Optional[str] = None

class KnowledgePoint(BaseModel):
    id: str
    title: str
    content: str
    images: Optional[List[Image]] = None
    source: SourceRef
    extracted_at: str


