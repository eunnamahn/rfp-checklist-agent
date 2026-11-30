"""RFP 파일을 올리면 체크리스트를 돌려주는 API."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse

from agent.agent import render_markdown, run_agent
from agent.llm import LLM, make_llm
from agent.loader import EmptyDocumentError, load_document

app = FastAPI(title="RFP 입찰 준비 체크리스트 에이전트")
MAX_BYTES = 30 * 1024 * 1024
ALLOWED = {".pdf", ".hwp", ".hwpx", ".txt"}


def get_llm() -> LLM:
    return make_llm(os.getenv("LLM_PROVIDER"))


@app.get("/health")
def health() -> dict:
    return {"ok": True}


async def _run(file: UploadFile, llm: LLM):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED:
        raise HTTPException(400, f"지원 형식: {sorted(ALLOWED)}")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "파일이 너무 큽니다(30MB 제한)")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(file.filename).name
        path.write_bytes(data)
        try:
            doc = load_document(path)
        except EmptyDocumentError as e:
            raise HTTPException(422, str(e))
    return run_agent(doc, llm)


@app.post("/checklist")
async def checklist(file: UploadFile = File(...), llm: LLM = Depends(get_llm)) -> dict:
    cl, trace = await _run(file, llm)
    return {"checklist": cl.to_dict(), "trace": trace}


@app.post("/checklist.md", response_class=PlainTextResponse)
async def checklist_md(file: UploadFile = File(...), llm: LLM = Depends(get_llm)) -> str:
    cl, _ = await _run(file, llm)
    return render_markdown(cl)
