from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from geekaca.agents import QuestionAgent, KnowledgeAgent
from geekaca.extractors.pdf_extractor import extract_pdf_to_document


app = typer.Typer(help="Geekaca Agents CLI")


def _write_jsonl(objects, out: Optional[Path]) -> None:
    lines = [json.dumps(obj, ensure_ascii=False) for obj in objects]
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines), encoding="utf-8")
        typer.echo(f"Wrote {len(lines)} lines to {out}")
    else:
        for line in lines:
            typer.echo(line)


@app.command(name="extract-pdf-structure")
def extract_pdf_structure(
    source: Path,
    out: Optional[Path] = typer.Option(None, help="Output JSON path"),
    strip_ruby: bool = typer.Option(True, help="Heuristically strip Japanese ruby/furigana"),
    extract_images: bool = typer.Option(True, help="Extract images to data/temp directory"),
) -> None:
    """Extract structured text/layout from a PDF into a JSON file following the document schema."""
    doc = extract_pdf_to_document(str(source), strip_ruby=strip_ruby, extract_images=extract_images)
    js = doc.model_dump()
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(js, ensure_ascii=False, indent=2), encoding="utf-8")
        typer.echo(f"Wrote structured document to {out}")
    else:
        typer.echo(json.dumps(js, ensure_ascii=False))

@app.command(name="extract-questions")
def extract_questions(source: Path, out: Optional[Path] = typer.Option(None, help="Output JSONL path")) -> None:
    """Extract questions from a document and output as JSONL."""
    agent = QuestionAgent()
    items = agent.extract_questions(str(source))
    _write_jsonl([x.model_dump() for x in items], out)


@app.command(name="extract-knowledge")
def extract_knowledge(source: Path, out: Optional[Path] = typer.Option(None, help="Output JSONL path")) -> None:
    """Extract knowledge points from a document and output as JSONL."""
    agent = KnowledgeAgent()
    items = agent.extract_knowledge(str(source))
    _write_jsonl([x.model_dump() for x in items], out)


def main() -> None:
    app()


if __name__ == "__main__":
    main()


