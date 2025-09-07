from __future__ import annotations

from typing import List

from geekaca.schemas.knowledge_schema import KnowledgePoint


class KnowledgeAgent:
    """Agent responsible for extracting knowledge points from documents.

    The concrete logic is intentionally left as placeholders for now.
    """

    def extract_knowledge(self, source_path: str) -> List[KnowledgePoint]:
        """Extract knowledge points from the given document path.

        Args:
            source_path: Path to the input document.

        Returns:
            A list of KnowledgePoint objects. Currently returns an empty list.
        """
        # TODO: implement parsing, OCR, and LLM-driven extraction
        return []


