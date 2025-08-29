from __future__ import annotations

from typing import List

from geekaca.schemas.question_schema import Question


class QuestionAgent:
    """Agent responsible for extracting questions from documents.

    The concrete logic is intentionally left as placeholders for now.
    """

    def extract_questions(self, source_path: str) -> List[Question]:
        """Extract questions from the given document path.

        Args:
            source_path: Path to the input document.

        Returns:
            A list of Question objects. Currently returns an empty list.
        """
        # TODO: implement parsing, OCR, and LLM-driven extraction
        return []


