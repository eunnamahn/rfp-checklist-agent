"""검색 단계 설정을 실험계획법으로 고르고, 문서 단위 부트스트랩으로 불확실성을 잰다. LLM 호출 없음.

요인 4개, 54개 설정(3 x 3 x 3 x 2):
  A chunk   조각 크기        400 / 700 / 1000 글자
  B overlap 겹침 비율        0 / 0.15 / 0.30
  C token   토큰화           bigram / word / bigram+word
  D query   질문 전처리      그대로 / 따옴표 안 사업명 제거

반응: recall@4 = 정답 문자열이 상위 4개 조각 안에 있는 질문 비율 (정답이 원문에 그대로 있는 38문항).

1) 54개를 모두 돌려 '정답'을 만든다(전체 요인 실험).
2) 그중 일부만 돌리는 설계(D-최적, 무작위)가 같은 결론에 닿는지 비교한다.
3) 최적 설정과 기본 설정의 차이를 문서 단위로 다시 뽑는 부트스트랩으로 잰다.

    python -m eval.retrieval_doe --data data/files
"""
from __future__ import annotations

import argparse, itertools, json, re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from agent.loader import load_document

CHUNK = [400, 700, 1000]
OVER = [0.0, 0.15, 0.30]
TOKEN = ["bigram", "word", "both"]
QUERY = ["raw", "strip"]
DEFAULT = (700, 0.15, "bigram", "raw")  # 에이전트의 현재 설정(700자, 겹침 100자)에 가장 가까운 점
K = 4


def norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s)).lower()


def tok(text: str, kind: str) -> list[str]:
    t = text.lower()
    out = []
    if kind in ("bigram", "both"):
        n = norm(t)
        out += [n[i:i + 2] for i in range(len(n) - 1)]
    if kind in ("word", "both"):
        out += re.findall(r"\w+", t)
    return out or [norm(t)]


def strip_title(q: str) -> str:
    return re.sub(r"['\"‘’“”「」『』][^'\"‘’“”「」『』]{4,}['\"‘’“”「」『』]", " ", q)


def chunks_of(doc, size: int, over: float) -> list[str]:
    step = max(1, int(size * (1 - over)))
    out = []
    for p in doc.pages:
        t = p.text
        for s in range(0, len(t), step):
            piece = t[s:s + size]
            if piece.strip():
                out.append(piece)
            if s + size >= len(t):
                break
    return out


def run_all(data: Path, golden: list[dict]) -> dict:
    qs = []
    for q in golden:
        if q.get("unanswerable"):
            continue
        gt = norm(q["ground_truth"])
        if not gt or len(gt) > 40:
            continue
        qs.append(q)
    docs = {}
    for q in qs:
        f = q["sourcefile"]
        if f not in docs:
            docs[f] = load_document(data / f)
    qs = [q for q in qs if norm(q["ground_truth"]) in norm(" ".join(p.text for p in docs[q["sourcefile"]].pages))]
    res = {}
    for size, over, kind in itertools.product(CHUNK, OVER, TOKEN):
        idx = {}
        for f, d in docs.items():
            ch = chunks_of(d, size, over)
            idx[f] = (ch, BM25Okapi([tok(c, kind) for c in ch]))
        for qmode in QUERY:
            hits = []
            for q in qs:
                ch, bm = idx[q["sourcefile"]]
                query = q["question"] if qmode == "raw" else strip_title(q["question"])
                sc = bm.get_scores(tok(query, kind))
                top = np.argsort(-sc)[:K]
                gt = norm(q["ground_truth"])
                hits.append(int(any(gt in norm(ch[i]) for i in top)))
            res[json.dumps([size, over, kind, qmode])] = hits
    return {"questions": [q["id"] for q in qs], "docs": [q["sourcefile"] for q in qs], "hits": res}


# ---------------------------------------------------------------- 설계와 분석
def model_row(c, inter: bool):
    size, over, kind, qmode = c
    a = [(-1, 0, 1)[CHUNK.index(size)]]
    a += [a[0] ** 2]
    b = [(-1, 0, 1)[OVER.index(over)]]
    b += [b[0] ** 2]
    t = [1.0 if kind == "word" else 0.0, 1.0 if kind == "both" else 0.0]
    d = [1.0 if qmode == "strip" else -1.0]
    row = [1.0] + a + b + t + d
    if inter:
        row += [a[0] * t[0], a[0] * t[1], t[0] * d[0], t[1] * d[0], a[0] * d[0], a[0] * b[0]]
    return row


def d_optimal(cands, n, inter, rng, iters=40):
    X = np.array([model_row(c, inter) for c in cands])
    idx = list(rng.choice(len(cands), n, replace=False))
    def logdet(ix):
        M = X[ix].T @ X[ix] + 1e-6 * np.eye(X.shape[1])
        return np.linalg.slogdet(M)[1]
    best = logdet(idx)
    for _ in range(iters):
        improved = False
        for i in range(n):
            for j in range(len(cands)):
                if j in idx:
                    continue
                trial = idx.copy(); trial[i] = j
                v = logdet(trial)
                if v > best + 1e-9:
                    best, idx, improved = v, trial, True
        if not improved:
            break
    return idx


def pick(cands, y, sel, inter):
    X = np.array([model_row(c, inter) for c in cands])
    beta, *_ = np.linalg.lstsq(X[sel], y[sel], rcond=None)
    return int(np.argmax(X @ beta))


def doc_bootstrap(hits_a, hits_b, docs, reps=5000, seed=0):
    """문서를 다시 뽑아 (a 비율, b 비율, 차이)의 95% 구간."""
    rng = np.random.default_rng(seed)
    ud = sorted(set(docs))
    by = {d: [i for i, x in enumerate(docs) if x == d] for d in ud}
    A, B, D = [], [], []
    for _ in range(reps):
        ix = [i for d in rng.choice(ud, len(ud)) for i in by[d]]
        a = np.mean([hits_a[i] for i in ix]); b = np.mean([hits_b[i] for i in ix])
        A.append(a); B.append(b); D.append(a - b)
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return q(A), q(B), q(D), float(np.mean(np.array(D) > 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/files")
    ap.add_argument("--golden", default="eval/golden_bidmate_v2.json")
    ap.add_argument("--cache", default="eval/results/retrieval_doe_runs.json")
    ap.add_argument("--runs", type=int, default=18, help="부분 설계의 실행 수")
    args = ap.parse_args()
    cache = Path(args.cache)
    if cache.exists():
        R = json.loads(cache.read_text(encoding="utf-8"))
    else:
        R = run_all(Path(args.data), json.load(open(args.golden, encoding="utf-8")))
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8")
    cands = [tuple(json.loads(k)) for k in R["hits"]]
    y = np.array([np.mean(v) for v in R["hits"].values()])
    n_q = len(R["questions"])
    best_i = int(np.argmax(y)); best = cands[best_i]
    dflt_i = cands.index(DEFAULT)
    print(f"질문 {n_q}개, 문서 {len(set(R['docs']))}개, 설정 {len(cands)}개 전부 실행")
    order = np.argsort(-y)
    print("상위 5개 설정 (recall@4):")
    for i in order[:5]:
        print(f"  {cands[i]}  {y[i]:.3f}")
    print(f"기본 설정 {DEFAULT}: {y[dflt_i]:.3f}  (54개 중 {int((y > y[dflt_i]).sum()) + 1}위)")

    # 주효과: 각 수준의 평균
    print("요인별 평균 recall@4:")
    for name, pos, levels in [("조각 크기", 0, CHUNK), ("겹침", 1, OVER), ("토큰화", 2, TOKEN), ("질문 전처리", 3, QUERY)]:
        print("  " + name + ": " + ", ".join(f"{lv}={np.mean([y[i] for i, c in enumerate(cands) if c[pos] == lv]):.3f}" for lv in levels))

    # 최적과 기본의 차이: 문서 단위 부트스트랩
    hb, hd = R["hits"][json.dumps(list(best))], R["hits"][json.dumps(list(DEFAULT))]
    (blo, bhi), (dlo, dhi), (difflo, diffhi), p_pos = doc_bootstrap(hb, hd, R["docs"])
    print(f"최적 {best}: {y[best_i]:.3f} [{blo:.2f}, {bhi:.2f}]")
    print(f"기본 {DEFAULT}: {y[dflt_i]:.3f} [{dlo:.2f}, {dhi:.2f}]")
    print(f"차이: {y[best_i]-y[dflt_i]:+.3f} [{difflo:+.2f}, {diffhi:+.2f}], 부트스트랩에서 최적이 더 나은 비율 {p_pos:.2f}")

    # 최적 근처: 최적과 통계적으로 구분되지 않는 설정 수 (차이 구간이 0을 포함)
    tie = 0
    for i, c in enumerate(cands):
        (_, _), (_, _), (lo, hi), _ = doc_bootstrap(hb, R["hits"][json.dumps(list(c))], R["docs"], reps=1000, seed=1)
        tie += lo <= 0
    print(f"최적과 차이 구간이 0을 포함하는 설정: {tie}/{len(cands)}")

    # 부분 설계: n개만 돌려서 고른 설정이 얼마나 좋은가
    gap = 0.02
    good = set(np.where(y >= y[best_i] - gap)[0])
    print(f"부분 설계 비교 ({args.runs}회 실행, 200번 반복, '좋은 설정' = 최적과 {gap:.2f} 이내 {len(good)}개)")
    for label, inter, mode in [("무작위 + 실행한 것 중 최고", False, "rand_max"),
                               ("D-최적(주효과) + 모형 예측", False, "dopt"),
                               ("D-최적(상호작용 포함) + 모형 예측", True, "dopt"),
                               ("D-최적(주효과) + 실행한 것 중 최고", False, "dopt_max"),
                               ("D-최적(주효과) + 모형 상위 3개 추가 실행", False, "dopt_top3")]:
        ok, got = 0, []
        for s in range(200):
            rng = np.random.default_rng(s)
            if mode == "rand_max":
                sel = list(rng.choice(len(cands), args.runs, replace=False))
                choice = sel[int(np.argmax(y[sel]))]
            elif mode == "dopt":
                sel = d_optimal(cands, args.runs, inter, rng)
                choice = pick(cands, y, sel, inter)
            elif mode == "dopt_max":
                sel = d_optimal(cands, args.runs, inter, rng)
                choice = sel[int(np.argmax(y[sel]))]
            else:  # 설계 n-3회 + 모형이 가장 좋다고 예측한 3개를 실제로 돌려 총 n회
                sel = d_optimal(cands, args.runs - 3, inter, rng)
                X = np.array([model_row(c, inter) for c in cands])
                beta, *_ = np.linalg.lstsq(X[sel], y[sel], rcond=None)
                pred = X @ beta
                extra = [int(i) for i in np.argsort(-pred) if int(i) not in sel][:3]
                sel = sel + extra
                choice = sel[int(np.argmax(y[sel]))]
            ok += choice in good; got.append(y[choice])
        print(f"  {label}: 좋은 설정 고를 확률 {ok/200:.2f}, 고른 설정의 평균 recall@4 {np.mean(got):.3f}")


if __name__ == "__main__":
    main()
