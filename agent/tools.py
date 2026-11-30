"""에이전트가 부를 수 있는 도구와, 체크리스트 항목을 받기 전에 확인하는 검증기."""
from __future__ import annotations

import json
import re

from .index import DocIndex, normalize
from .schema import CATEGORIES, Checklist, ChecklistItem, Document, RejectedItem

NUM_RE = re.compile(r"\d[\d,\.]*")

PATTERNS = {
    "date": re.compile(r"\d{4}\s*[.\-년]\s*\d{1,2}\s*[.\-월]\s*\d{1,2}\s*일?"),
    "amount": re.compile(r"[\d,]+\s*(?:원|천원|백만원|억원|만원)"),
    "duration": re.compile(r"(?:계약일로부터|착수일로부터)?\s*\d+\s*(?:개월|일간|일 이내|년)"),
}

TOOL_SPECS = [
    {
        "name": "search_rfp",
        "description": "RFP 본문에서 질의와 관련된 조각을 찾는다. 결과에는 쪽 번호가 붙는다.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "k": {"type": "integer", "default": 4}},
            "required": ["query"],
        },
    },
    {
        "name": "read_page",
        "description": "특정 쪽의 전체 텍스트를 읽는다.",
        "parameters": {
            "type": "object",
            "properties": {"page": {"type": "integer"}},
            "required": ["page"],
        },
    },
    {
        "name": "find_patterns",
        "description": "날짜(date), 금액(amount), 기간(duration) 표현을 쪽 번호와 함께 모두 찾는다.",
        "parameters": {
            "type": "object",
            "properties": {"kind": {"type": "string", "enum": list(PATTERNS)}},
            "required": ["kind"],
        },
    },
    {
        "name": "add_item",
        "description": (
            "체크리스트 항목 하나를 추가한다. evidence_quote는 해당 쪽 원문을 그대로 옮긴 문장이어야 하고, "
            "item에 쓴 숫자는 evidence_quote에 있어야 한다. 검증에 실패하면 이유가 돌아온다."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "enum": CATEGORIES},
                "item": {"type": "string"},
                "evidence_quote": {"type": "string"},
                "page": {"type": "integer"},
            },
            "required": ["category", "item", "evidence_quote", "page"],
        },
    },
    {
        "name": "finish",
        "description": "체크리스트 작성을 마친다.",
        "parameters": {"type": "object", "properties": {}},
    },
]


def verify_item(doc: Document, category: str, item: str, quote: str, page: int) -> str | None:
    """항목을 받아도 되면 None, 아니면 거절 이유를 돌려준다."""
    if category not in CATEGORIES:
        return f"알 수 없는 분류: {category}"
    p = doc.page(page)
    if p is None:
        return f"{page}쪽이 없음"
    q = normalize(quote)
    if len(q) < 6:
        return "근거 인용이 너무 짧음"
    if q not in normalize(p.text):
        # 쪽 번호만 틀린 경우를 구분해 알려 준다
        for other in doc.pages:
            if q in normalize(other.text):
                return f"인용문은 {page}쪽이 아니라 {other.number}쪽에 있음"
        return "인용문이 원문에 없음"
    quote_nums = {n.replace(",", "") for n in NUM_RE.findall(quote)}
    for n in NUM_RE.findall(item):
        if n.replace(",", "").rstrip(".") not in {x.rstrip(".") for x in quote_nums}:
            return f"항목의 숫자 {n}이 인용문에 없음"
    return None


class ToolBox:
    def __init__(self, doc: Document, checklist: Checklist):
        self.doc = doc
        self.index = DocIndex(doc)
        self.checklist = checklist

    def call(self, name: str, args: dict) -> str:
        self.checklist.tool_calls += 1
        fn = getattr(self, f"_{name}", None)
        if fn is None:
            return json.dumps({"error": f"없는 도구: {name}"}, ensure_ascii=False)
        try:
            return json.dumps(fn(**args), ensure_ascii=False)
        except TypeError as e:
            return json.dumps({"error": f"인자 오류: {e}"}, ensure_ascii=False)

    def _search_rfp(self, query: str, k: int = 4) -> dict:
        hits = self.index.search(query, k=min(max(k, 1), 8))
        return {"results": [{"page": c.page, "text": c.text} for c in hits]}

    def _read_page(self, page: int) -> dict:
        p = self.doc.page(page)
        return {"page": page, "text": p.text} if p else {"error": f"{page}쪽이 없음"}

    def _find_patterns(self, kind: str) -> dict:
        pat = PATTERNS.get(kind)
        if pat is None:
            return {"error": f"kind는 {list(PATTERNS)} 중 하나"}
        found = []
        for p in self.doc.pages:
            for m in pat.finditer(p.text):
                s = max(m.start() - 40, 0)
                found.append({"page": p.number, "match": m.group(0), "context": p.text[s : m.end() + 40]})
        return {"matches": found[:30]}

    def _add_item(self, category: str, item: str, evidence_quote: str, page: int) -> dict:
        reason = verify_item(self.doc, category, item, evidence_quote, page)
        if reason:
            self.checklist.rejected.append(RejectedItem(category, item, evidence_quote, page, reason))
            return {"accepted": False, "reason": reason}
        key = (category, normalize(item))
        if any((it.category, normalize(it.item)) == key for it in self.checklist.items):
            return {"accepted": False, "reason": "이미 있는 항목"}
        self.checklist.items.append(ChecklistItem(category, item, evidence_quote, page))
        return {"accepted": True, "count": len(self.checklist.items)}

    def _finish(self) -> dict:
        self.checklist.finished = True
        return {"done": True, "items": len(self.checklist.items)}
