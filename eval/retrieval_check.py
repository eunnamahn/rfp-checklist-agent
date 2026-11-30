"""LLM 없이 검색 단계만 확인: 골든셋 정답 문자열이 BM25 상위 k개 조각 안에 있는가.

    python -m eval.retrieval_check --data data/files
"""
import argparse, json, re
from pathlib import Path
from agent.loader import load_document
from agent.index import DocIndex, normalize

def norm(s): return re.sub(r"\s+", "", normalize(str(s)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/files")
    ap.add_argument("--golden", default="eval/golden_bidmate_v2.json")
    args = ap.parse_args()
    g = json.load(open(args.golden, encoding="utf-8"))
    idx = {}
    rows = []
    for q in g:
        if q.get("unanswerable"): continue
        gt = norm(q["ground_truth"])
        if not gt or len(gt) > 40: continue   # 긴 서술형 정답은 문자열 포함 판정이 안 됨
        p = Path(args.data) / q["sourcefile"]
        if not p.exists(): continue
        if p not in idx:
            doc = load_document(p); idx[p] = (doc, DocIndex(doc))
        doc, ix = idx[p]
        indoc = gt in norm(" ".join(pg.text for pg in doc.pages))
        hits = {k: any(gt in norm(c.text) for c in ix.search(q["question"], k=k)) for k in (1, 4, 10)}
        rows.append((q["id"], indoc, hits))
    n = len(rows); inn = [r for r in rows if r[1]]
    print(f"문자열 판정 가능한 질문 {n}건, 정답이 원문에 그대로 있는 질문 {len(inn)}건")
    for k in (1, 4, 10):
        h = sum(r[2][k] for r in inn)
        print(f"  recall@{k}: {h}/{len(inn)} = {h/len(inn):.2f}")
    print("놓친 질문(@4):", [r[0] for r in inn if not r[2][4]])

if __name__ == "__main__":
    main()
