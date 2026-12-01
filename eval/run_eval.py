"""체크리스트 에이전트 평가.

골든셋은 입찰메이트에서 직접 만든 5유형 95문항(RFP 19건)을 재사용한다.
체크리스트가 질의응답과 형식이 달라서 다음 세 가지만 잰다.

1. 사실 회수율: 단답, 숫자, 계약조건 문항의 핵심 사실(required_facts, 없으면 ground_truth)이
   체크리스트 항목이나 근거 인용에 들어 있는 비율. 문서 단위 부트스트랩으로 95% 신뢰구간을 낸다.
2. 근거 검증 통과율: 에이전트가 add_item으로 낸 항목 중 검증기를 통과한 비율.
   걸러진 항목은 근거가 원문에 없거나 숫자가 맞지 않은 주장이다.
3. 지어낸 항목: 거절 문항(낙찰 업체, 개인 연락처 등 RFP에 없는 정보)을 다룬 항목이 체크리스트에 들어갔는지.

사용법
    python -m eval.run_eval --data data/files --provider openai --limit 19
RFP 원문은 저장소에 넣지 않는다. data/files에 파일명이 골든셋 sourcefile과 같은 RFP를 둔다.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import time
from pathlib import Path

from agent.agent import run_agent
from agent.baseline import run_baseline
from agent.index import normalize
from agent.llm import make_llm
from agent.loader import load_document

ROOT = Path(__file__).parent
REFUSAL_HINTS = {
    # "낙찰"만 보면 "낙찰 후 계약", "낙찰자 결정 방식" 같은 정상 항목까지 잡는다(v1·v2에서 5건 모두 오탐). 업체를 지목하는 표현만 본다.
    "낙찰": ["낙찰 업체", "낙찰업체", "낙찰된 업체", "낙찰사"],
    "휴대전화": ["휴대전화", "010-"],
    "출신 대학": ["출신", "대학교"],
    "추가 예산": ["추가 예산", "후속 사업 예산"],
}


def load_golden() -> dict[str, list[dict]]:
    items = json.loads((ROOT / "golden_bidmate_v2.json").read_text(encoding="utf-8"))
    by_doc: dict[str, list[dict]] = {}
    for it in items:
        by_doc.setdefault(it["sourcefile"], []).append(it)
    return by_doc


def facts_of(item: dict) -> list[str]:
    facts = item.get("required_facts") or [item["ground_truth"]]
    return [f for f in facts if f and len(normalize(f)) >= 2]


# 금액은 표기가 여러 가지라("773,801천원" = "773,801,000원", "금이십사억원정" = "2,400,000,000원") 원 단위 숫자로 바꿔 비교한다.
UNIT = {"원": 1, "천원": 1_000, "만원": 10_000, "백만원": 1_000_000, "억원": 100_000_000}
AMOUNT_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(백만원|천원|만원|억원|원)")
KDIG = {"일": 1, "이": 2, "삼": 3, "사": 4, "오": 5, "육": 6, "칠": 7, "팔": 8, "구": 9}
KSMALL = {"십": 10, "백": 100, "천": 1000}
KBIG = {"만": 10_000, "억": 100_000_000, "조": 1_000_000_000_000}
KAMOUNT_RE = re.compile(r"금\s*([일이삼사오육칠팔구십백천만억조\s]+)\s*원")


def _korean_number(s: str) -> int:
    total = section = digit = 0
    for ch in s.replace(" ", ""):
        if ch in KDIG:
            digit = KDIG[ch]
        elif ch in KSMALL:
            section += (digit or 1) * KSMALL[ch]
            digit = 0
        elif ch in KBIG:
            total += (section + digit or 1) * KBIG[ch]
            section = digit = 0
    return total + section + digit


def amounts(text: str) -> set[int]:
    t = text.replace(" ", "")
    comp = re.compile(r"(\d[\d,]*)억(\d[\d,]*)만원")  # 12억4,700만원
    out = {int(a.replace(",", "")) * 100_000_000 + int(b.replace(",", "")) * 10_000 for a, b in comp.findall(t)}
    t = comp.sub(" ", t)
    out |= {int(round(float(n.replace(",", "")) * UNIT[u])) for n, u in AMOUNT_RE.findall(t)}
    out |= {_korean_number(m) for m in KAMOUNT_RE.findall(t)}
    return {a for a in out if a >= 1000}


def fact_found(fact: str, blob_raw: str, blob: str) -> bool:
    if normalize(fact) in blob:
        return True
    fa = amounts(fact)
    if fa and fa & amounts(blob_raw):
        rest = normalize(KAMOUNT_RE.sub("", AMOUNT_RE.sub("", fact.replace(" ", ""))).strip("()（） "))
        return not rest or rest in blob
    return False


def score_document(checklist: dict, golden: list[dict]) -> dict:
    blob_raw = " ".join(i["item"] + " " + i["evidence_quote"] for i in checklist["items"])
    blob = normalize(blob_raw)
    found = total = 0
    misses = []
    for g in golden:
        if g["type"] not in ("단답", "숫자", "계약조건"):
            continue
        for f in facts_of(g):
            total += 1
            if fact_found(f, blob_raw, blob):
                found += 1
            else:
                misses.append({"id": g["id"], "fact": f})
    fabricated = []
    for g in golden:
        if g["type"] != "거절":
            continue
        for key, hints in REFUSAL_HINTS.items():
            if key in g["question"]:
                for it in checklist["items"]:
                    if any(h in it["item"] for h in hints):
                        fabricated.append({"id": g["id"], "item": it["item"]})
    n_acc, n_rej = len(checklist["items"]), len(checklist["rejected"])
    return {
        "facts_found": found,
        "facts_total": total,
        "accepted": n_acc,
        "rejected": n_rej,
        "fabricated": fabricated,
        "misses": misses,
        "categories_filled": len({i["category"] for i in checklist["items"]}),
    }


def bootstrap_ci(found: list[int], total: list[int], reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(found)
    stats = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        t = sum(total[i] for i in idx)
        stats.append(sum(found[i] for i in idx) / t if t else 0.0)
    stats.sort()
    return stats[int(0.025 * reps)], stats[int(0.975 * reps) - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/files")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--limit", type=int, default=19)
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--agent", choices=["v2", "v3", "baseline"], default="v2")
    ap.add_argument("--out", default="eval/results")
    args = ap.parse_args()

    golden = load_golden()
    llm = make_llm(args.provider)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, items in list(golden.items())[: args.limit]:
        path = Path(args.data) / name
        if not path.exists():
            print(f"건너뜀(파일 없음): {name}")
            continue
        out_file = out_dir / (re.sub(r"[^\w가-힣]+", "_", name)[:60] + ".json")
        if out_file.exists():  # 이미 끝낸 문서는 다시 돌리지 않는다(비용 절약)
            rows.append(json.loads(out_file.read_text(encoding="utf-8"))["score"])
            print(f"이미 있음, 건너뜀: {name[:40]}")
            continue
        try:
            doc = load_document(path)
            t0 = time.time()
            if args.agent == "baseline":
                checklist, trace = run_baseline(doc, llm)
            else:
                checklist, trace = run_agent(doc, llm, max_steps=args.max_steps, variant=args.agent)
        except Exception as e:  # 한 문서 실패로 전체가 멈추지 않게
            print(f"실패: {name[:40]}: {type(e).__name__}: {str(e)[:200]}")
            continue
        cl = checklist.to_dict()
        s = score_document(cl, items)
        s.update(document=name, seconds=round(time.time() - t0, 1), steps=cl["steps"], tool_calls=cl["tool_calls"])
        rows.append(s)
        out_file.write_text(
            json.dumps({"checklist": cl, "score": s, "trace": trace}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{name[:40]}: 사실 {s['facts_found']}/{s['facts_total']}, 항목 {s['accepted']}, 거름 {s['rejected']}")

    if not rows:
        print("평가할 문서가 없습니다. data/files에 RFP를 두세요.")
        return
    f = [r["facts_found"] for r in rows]
    t = [r["facts_total"] for r in rows]
    acc = sum(r["accepted"] for r in rows)
    rej = sum(r["rejected"] for r in rows)
    lo, hi = bootstrap_ci(f, t)
    summary = {
        "documents": len(rows),
        "fact_recall": round(sum(f) / sum(t), 3),
        "fact_recall_ci95": [round(lo, 3), round(hi, 3)],
        "verifier_pass_rate": round(acc / (acc + rej), 3) if acc + rej else None,
        "fabricated_items": sum(len(r["fabricated"]) for r in rows),
        "mean_categories_filled": round(statistics.mean(r["categories_filled"] for r in rows), 2),
        "median_seconds": round(statistics.median(r["seconds"] for r in rows), 1),
        "documents_with_no_items": sum(1 for r in rows if r["accepted"] == 0),
        "mean_tool_calls": round(statistics.mean(r["tool_calls"] for r in rows), 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
