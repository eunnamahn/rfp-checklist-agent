from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent.agent import render_markdown, run_agent
from agent.llm import ScriptedLLM
from agent.loader import EmptyDocumentError, load_document
from agent.tools import verify_item
from eval.run_eval import bootstrap_ci, score_document

FIX = Path(__file__).parent / "fixtures" / "sample_rfp.txt"


@pytest.fixture
def doc():
    return load_document(FIX)


def test_loader_splits_pages(doc):
    assert len(doc.pages) == 3
    assert "사업예산" in doc.pages[0].text


def test_empty_document_raises(tmp_path):
    p = tmp_path / "empty.txt"
    p.write_text("   \n  ", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        load_document(p)


def test_verifier_accepts_exact_quote(doc):
    assert verify_item(doc, "기본 정보", "사업기간 6개월", "사업기간: 계약체결일로부터 6개월", 1) is None


def test_verifier_rejects_invented_quote(doc):
    assert verify_item(doc, "기본 정보", "사업기간 12개월", "사업기간: 계약체결일로부터 12개월", 1) == "인용문이 원문에 없음"


def test_verifier_rejects_number_not_in_quote(doc):
    reason = verify_item(doc, "기본 정보", "예산 5억원", "사업예산: 금 300,000,000원(부가가치세 포함)", 1)
    assert reason and "숫자" in reason


def test_verifier_points_to_right_page(doc):
    reason = verify_item(doc, "계약과 평가", "협상에 의한 계약", "계약방식: 협상에 의한 계약", 1)
    assert reason == "인용문은 1쪽이 아니라 2쪽에 있음"


def test_agent_loop_with_scripted_llm(doc):
    llm = ScriptedLLM([
        [("search_rfp", {"query": "제출 서류"})],
        [("find_patterns", {"kind": "date"})],
        [
            ("add_item", {"category": "제출 서류", "item": "제안서 10부, 가격제안서 1부, 사업자등록증 사본",
                          "evidence_quote": "제출 서류: 제안서 10부, 가격제안서 1부, 사업자등록증 사본 1부", "page": 2}),
            ("add_item", {"category": "일정", "item": "제안서 제출 2026. 3. 20. 17:00",
                          "evidence_quote": "제출 기한: 2026. 3. 20. 17:00까지", "page": 2}),
            # 지어낸 항목: 검증기가 막아야 한다
            ("add_item", {"category": "참가 자격", "item": "ISO 27001 인증 보유",
                          "evidence_quote": "ISO 27001 인증을 보유한 자", "page": 1}),
        ],
        [("finish", {})],
    ])
    cl, trace = run_agent(doc, llm)
    assert cl.finished
    assert [i.category for i in cl.items] == ["제출 서류", "일정"]
    assert len(cl.rejected) == 1 and cl.rejected[0].reason == "인용문이 원문에 없음"
    # 거절 이유가 다음 턴에 모델에게 전달됐는지
    last_msgs = llm.seen[-1]
    assert any("인용문이 원문에 없음" in m.get("content", "") for m in last_msgs if m["role"] == "tool")
    md = render_markdown(cl)
    assert "제안서 10부" in md and "문서에서 근거를 찾지 못함" in md


def test_score_document_and_ci():
    cl = {"items": [{"category": "계약과 평가", "item": "계약방식 협상에 의한 계약", "evidence_quote": "계약방식: 협상에 의한 계약"}], "rejected": []}
    golden = [
        {"id": "a", "type": "계약조건", "ground_truth": "협상에 의한 계약", "required_facts": ["협상에 의한 계약"], "question": ""},
        {"id": "b", "type": "숫자", "ground_truth": "6개월", "required_facts": ["6개월"], "question": ""},
        {"id": "c", "type": "거절", "ground_truth": "", "required_facts": [], "question": "최종 낙찰 업체는?"},
    ]
    s = score_document(cl, golden)
    assert (s["facts_found"], s["facts_total"]) == (1, 2)
    assert s["fabricated"] == []
    lo, hi = bootstrap_ci([1, 2, 0], [2, 2, 2])
    assert 0 <= lo <= hi <= 1


def test_api_with_scripted_llm():
    from api.main import app, get_llm

    app.dependency_overrides[get_llm] = lambda: ScriptedLLM([
        [("add_item", {"category": "계약과 평가", "item": "협상에 의한 계약",
                       "evidence_quote": "계약방식: 협상에 의한 계약", "page": 2})],
        [("finish", {})],
    ])
    client = TestClient(app)
    assert client.get("/health").json() == {"ok": True}
    r = client.post("/checklist", files={"file": ("rfp.txt", FIX.read_bytes(), "text/plain")})
    assert r.status_code == 200
    assert r.json()["checklist"]["items"][0]["item"] == "협상에 의한 계약"
    bad = client.post("/checklist", files={"file": ("x.exe", b"abc", "application/octet-stream")})
    assert bad.status_code == 400
    app.dependency_overrides.clear()


def test_html_pages_with_scripted_llm():
    from api.main import app, get_llm

    app.dependency_overrides[get_llm] = lambda: ScriptedLLM([
        [("add_item", {"category": "계약과 평가", "item": "협상에 의한 계약",
                       "evidence_quote": "계약방식: 협상에 의한 계약", "page": 2}),
         ("add_item", {"category": "기본 정보", "item": "사업 금액 9억 원",
                       "evidence_quote": "없는 문장 <script>", "page": 1})],
        [("finish", {})],
    ])
    client = TestClient(app)
    assert "체크리스트 만들기" in client.get("/").text
    r = client.post("/checklist.html", files={"file": ("rfp.txt", FIX.read_bytes(), "text/plain")})
    assert r.status_code == 200
    assert "협상에 의한 계약" in r.text and "2쪽" in r.text
    assert "검증기가 걸러 낸 항목" in r.text and "<script>" not in r.text
    app.dependency_overrides.clear()
