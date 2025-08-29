from __future__ import annotations

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class SourceRef(BaseModel):
    file: str = Field(..., description="Source filename")
    page: Optional[int] = Field(None, description="Page number for PDFs")
    slide: Optional[int] = Field(None, description="Slide number for PPTX")
    block_ids: Optional[List[str]] = Field(None, description="IDs of layout blocks used")


class Question(BaseModel):
    id: str
    stem: str
    description: Optional[str] = None
    options: Optional[List[str]] = None
    answer: Optional[str] = None
    explanation: Optional[str] = None
    source: SourceRef
    extracted_at: str
    confidence: Optional[float] = None
    extra: Optional[Dict[str, Any]] = None


