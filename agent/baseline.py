"""에이전트 없이 만드는 비교 기준.

분류마다 정해 둔 질의로 BM25 검색을 한 번씩 하고, 금액·날짜 패턴과 함께 모은 근거를
LLM에 한 번만 보내 add_item을 한꺼번에 부르게 한다. 검증기는 에이전트와 같다.
도구를 고르거나 다시 찾는 단계가 없으므로, 에이전트 구조가 실제로 도움이 되는지 비교할 수 있다.
"""
from __future__ import annotations

import json

from .llm import LLM
from .schema import Checklist, Document
from .tools import TOOL_SPECS, ToolBox

QUERIES = {
    "기본 정보": ["사업명 발주기관 사업 개요", "사업 금액 예산 부가세", "사업 기간 계약 기간", "담당 부서 담당자 문의"],
    "참가 자격": ["입찰 참가 자격 요건", "중소기업 공동수급 하도급"],
    "제출 서류": ["제출 서류 제안서 구비서류"],
    "일정": ["제안서 제출 마감 일시 발표"],
    "계약과 평가": ["입찰 방식 계약 방법 협상에 의한 계약", "평가 방법 배점 기술평가 가격평가", "낙찰자 결정 우선협상대상자"],
    "유의 사항": ["유의 사항 주의 기타"],
}

PROMPT = """아래는 RFP '{name}'에서 찾은 근거 조각입니다. 입찰 담당자가 준비할 체크리스트 항목을 만들어
add_item을 한꺼번에 여러 개 부르세요. evidence_quote는 조각의 원문을 고치지 말고 그대로 옮기고, page는 그 조각의 쪽 번호입니다.
조각에 없는 내용은 넣지 않습니다. 마지막에 finish를 부르세요.

{chunks}"""


def run_baseline(doc: Document, llm: LLM, k: int = 3) -> tuple[Checklist, dict]:
    checklist = Checklist(document=doc.name)
    tools = ToolBox(doc, checklist)
    seen, parts = set(), []
    for cat, qs in QUERIES.items():
        for q in qs:
            for c in tools.index.search(q, k=k):
                key = (c.page, c.text[:80])
                if key not in seen:
                    seen.add(key)
                    parts.append(f"[{c.page}쪽] {c.text}")
    for kind in ("amount", "date"):
        for m in json.loads(tools.call("find_patterns", {"kind": kind}))["matches"][:10]:
            parts.append(f"[{m['page']}쪽] …{m['context']}…")
    specs = [t for t in TOOL_SPECS if t["name"] in ("add_item", "finish")]
    messages = [{"role": "user", "content": PROMPT.format(name=doc.name, chunks="\n\n".join(parts))}]
    checklist.steps = 1
    reply = llm.chat(messages, specs, force_tool=True)
    for c in reply.tool_calls:
        tools.call(c.name, c.args)
    checklist.finished = True
    return checklist, {"steps": [{"step": 1, "tools": [c.name for c in reply.tool_calls]}], "context_chars": sum(len(p) for p in parts)}
