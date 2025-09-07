from __future__ import annotations

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class SourceRef(BaseModel):
    file: str = Field(..., description="Source filename")
    page: Optional[int] = Field(None, description="Page number for PDFs")


class Question(BaseModel):
    id: str
    stem: str
    description: Optional[str] = None
    blank_sentences: Optional[List[str]] = None
    options: Optional[List[str]] = None
    answer: Optional[str] = None
    explanation: Optional[str] = None
    source: SourceRef
    extracted_at: str
    confidence: Optional[float] = None
    extra: Optional[Dict[str, Any]] = None


