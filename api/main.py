"""RFP 파일을 올리면 체크리스트를 돌려주는 API."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse

from agent.agent import render_markdown, run_agent
from agent.render_html import render_html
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
    return run_agent(doc, llm, variant=os.getenv("AGENT_VARIANT", "v3"))


@app.post("/checklist")
async def checklist(file: UploadFile = File(...), llm: LLM = Depends(get_llm)) -> dict:
    cl, trace = await _run(file, llm)
    return {"checklist": cl.to_dict(), "trace": trace}


@app.post("/checklist.md", response_class=PlainTextResponse)
async def checklist_md(file: UploadFile = File(...), llm: LLM = Depends(get_llm)) -> str:
    cl, _ = await _run(file, llm)
    return render_markdown(cl)


UPLOAD_PAGE = """<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RFP 체크리스트 에이전트</title><style>
body{margin:0;font-family:"Pretendard","Apple SD Gothic Neo","Malgun Gothic",system-ui,sans-serif;background:#f7f8fa;color:#1d2433}
main{max-width:640px;margin:80px auto;padding:0 20px}h1{font-size:24px;margin:0 0 6px}p{color:#5b6476}
form{background:#fff;border:1px solid #e3e6ec;border-radius:12px;padding:24px;margin-top:20px}
input[type=file]{display:block;margin:0 0 16px}button{background:#1f4e8c;color:#fff;border:0;border-radius:8px;padding:10px 18px;font-size:15px;cursor:pointer}
#wait{display:none;margin-top:16px;color:#1f4e8c}</style></head><body><main>
<h1>RFP 입찰 준비 체크리스트</h1>
<p>RFP(HWP, PDF)를 올리면 에이전트가 문서를 찾아 읽고, 원문 인용과 쪽 번호가 붙은 체크리스트를 만듭니다. 인용이 원문에 없는 항목은 검증기가 거릅니다.</p>
<form action="/checklist.html" method="post" enctype="multipart/form-data" onsubmit="document.getElementById('wait').style.display='block'">
<input type="file" name="file" accept=".hwp,.hwpx,.pdf,.txt" required><button type="submit">체크리스트 만들기</button>
<div id="wait">에이전트가 문서를 읽는 중입니다. 보통 30초~1분 걸립니다.</div></form></main></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return UPLOAD_PAGE


@app.post("/checklist.html", response_class=HTMLResponse)
async def checklist_html(file: UploadFile = File(...), llm: LLM = Depends(get_llm)) -> str:
    cl, trace = await _run(file, llm)
    return render_html(cl.to_dict(), stats={"걸린 시간": f"{trace['seconds']:.0f}초"})
