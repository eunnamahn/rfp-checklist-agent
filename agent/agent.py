"""RFP를 읽고 입찰 준비 체크리스트를 만드는 tool calling 에이전트."""
from __future__ import annotations

import json
import time

from .llm import LLM
from .schema import CATEGORIES, Checklist, Document
from .tools import TOOL_SPECS, ToolBox

SYSTEM_PROMPT = f"""당신은 공공기관 RFP(제안요청서)를 읽고 입찰 담당자가 준비할 체크리스트를 만드는 도우미입니다.

분류: {", ".join(CATEGORIES)}

규칙
1. 먼저 search_rfp, find_patterns, read_page로 근거를 찾고, 찾은 내용만 add_item으로 추가합니다.
2. evidence_quote에는 원문 문장을 고치지 말고 그대로 옮깁니다. item에 쓴 숫자와 날짜는 인용문에 있어야 합니다.
3. add_item이 거절되면 이유를 읽고 인용문이나 쪽 번호를 고쳐 다시 시도하거나, 근거가 없으면 그 항목을 포기합니다.
4. 문서에 없는 내용은 추측해서 넣지 않습니다. 빈 분류가 있어도 괜찮습니다.
5. 근거를 하나 찾으면 바로 add_item으로 추가합니다. 여러 개를 모아 두었다가 마지막에 한꺼번에 넣지 않습니다.
6. 분류마다 확인한 뒤 finish를 부릅니다. 단계 수가 정해져 있으니 같은 쪽을 반복해서 읽지 않습니다."""


def run_agent(doc: Document, llm: LLM, max_steps: int = 20) -> tuple[Checklist, dict]:
    checklist = Checklist(document=doc.name)
    tools = ToolBox(doc, checklist)
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"문서 '{doc.name}'(총 {len(doc.pages)}쪽)의 입찰 준비 체크리스트를 만들어 주세요."},
    ]
    t0 = time.time()
    steps_log: list[dict] = []
    for step in range(max_steps):
        checklist.steps += 1
        left = max_steps - step
        if left == 3:
            messages.append({"role": "user", "content": "남은 단계가 3번입니다. 지금까지 읽은 근거로 add_item을 호출하고 finish를 부르세요."})
        # 글로만 답하면 단계만 쓰고 항목이 안 생긴다(v1에서 19개 중 6개 문서가 0개로 끝남). 매번 도구 하나는 부르게 한다.
        reply = llm.chat(messages, TOOL_SPECS, force_tool=True)
        steps_log.append({"step": step + 1, "tools": [c.name for c in reply.tool_calls], "text": (reply.text or "")[:200]})
        if not reply.tool_calls:
            messages.append({"role": "assistant", "content": reply.text or "(빈 답)"})
            messages.append({"role": "user", "content": "도구로 근거를 찾아 add_item으로 추가하거나 finish를 불러 주세요."})
            continue
        messages.append({
            "role": "assistant",
            "content": reply.text,
            "tool_calls": [{"id": c.id, "name": c.name, "args": c.args} for c in reply.tool_calls],
        })
        for c in reply.tool_calls:
            result = tools.call(c.name, c.args)
            messages.append({"role": "tool", "tool_call_id": c.id, "content": result})
        if checklist.finished:
            break
    trace = {"seconds": round(time.time() - t0, 2), "messages": len(messages), "steps": steps_log}
    return checklist, trace


def render_markdown(checklist: Checklist) -> str:
    lines = [f"# 입찰 준비 체크리스트: {checklist.document}", ""]
    for cat in CATEGORIES:
        items = [i for i in checklist.items if i.category == cat]
        lines.append(f"## {cat}")
        if not items:
            lines.append("- 문서에서 근거를 찾지 못함")
        for it in items:
            lines.append(f"- [ ] {it.item} (p.{it.page}: \"{it.evidence_quote}\")")
        lines.append("")
    if checklist.rejected:
        lines.append(f"검증에서 걸러진 항목 {len(checklist.rejected)}건")
    return "\n".join(lines)


def to_json(checklist: Checklist) -> str:
    return json.dumps(checklist.to_dict(), ensure_ascii=False, indent=2)
