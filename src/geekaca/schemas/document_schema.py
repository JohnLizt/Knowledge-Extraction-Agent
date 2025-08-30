from __future__ import annotations

from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field


class DocSourceRef(BaseModel):
    file: str = Field(..., description="Source filename")
    page: Optional[int] = Field(None, description="Page number for PDFs (1-based)")
    slide: Optional[int] = Field(None, description="Slide number for PPTX (1-based)")
    block_ids: Optional[List[str]] = Field(None, description="IDs of layout blocks used")


class BoundingBox(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float


class TextSpan(BaseModel):
    text: str
    bbox: BoundingBox
    font: Optional[str] = None
    size: Optional[float] = None
    color: Optional[str] = None
    flags: Optional[int] = None


class TextLine(BaseModel):
    bbox: BoundingBox
    spans: List[TextSpan]


class Block(BaseModel):
    id: str
    kind: Literal["text", "image", "other"] = Field("text")
    bbox: BoundingBox
    lines: Optional[List[TextLine]] = None
    image_ref: Optional[str] = Field(None, description="Optional image name/hash if extracted separately")
    extra: Optional[Dict[str, Any]] = None


class Page(BaseModel):
    index: int = Field(..., description="1-based page index")
    width: float
    height: float
    rotation: int = 0
    blocks: List[Block]


class Document(BaseModel):
    source: DocSourceRef
    pages: List[Page]
    extracted_at: str
    engine: str = Field("pymupdf", description="Extraction engine name")
    engine_version: Optional[str] = None
    extra: Optional[Dict[str, Any]] = None


