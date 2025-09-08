from __future__ import annotations

from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field


class SourceRef(BaseModel):
    file: str = Field(..., description="Source filename")
    page: Optional[int] = Field(None, description="Page number for PDFs")

class Image(BaseModel):
    data: str
    confidence: Optional[float] = None
    reason: Optional[str] = None

class Question(BaseModel):
    id: str
    stem: str
    description: Optional[str] = None
    type: Optional[str] = None
    options: Optional[List[str]] = None
    sentences: Optional[List[str]] = None
    answer: Union[str, List[str]] = None
    explanation: Optional[str] = None
    images: Optional[List[Image]] = None
    source: SourceRef
    extracted_at: str
    confidence: Optional[float] = None
    extra: Optional[Dict[str, Any]] = None


