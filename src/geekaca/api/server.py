from __future__ import annotations

from typing import List, Optional
from fastapi import FastAPI, UploadFile
from fastapi.responses import JSONResponse

from geekaca.agents import QuestionAgent, KnowledgeAgent


app = FastAPI(title="Geekaca Agents API")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/extract/questions")
async def extract_questions(file_path: Optional[str] = None, files: Optional[List[UploadFile]] = None) -> JSONResponse:
    # Minimal placeholder: use file_path if provided; file uploads are not stored yet
    agent = QuestionAgent()
    items = agent.extract_questions(source_path=file_path or "")
    return JSONResponse([item.model_dump() for item in items])


@app.post("/extract/knowledge")
async def extract_knowledge(file_path: Optional[str] = None, files: Optional[List[UploadFile]] = None) -> JSONResponse:
    agent = KnowledgeAgent()
    items = agent.extract_knowledge(source_path=file_path or "")
    return JSONResponse([item.model_dump() for item in items])


def main() -> None:
    import uvicorn

    uvicorn.run("geekaca.api.server:app", host="0.0.0.0", port=8000, reload=False)


