"""저장된 체크리스트를 같은 채점 규칙으로 다시 채점하고, 버전끼리 문서 단위 부트스트랩으로 비교한다. API 호출 없음.

    python -m eval.compare --dirs v1=eval/results v2=eval/results_v2 baseline=eval/results_baseline v3=eval/results_v3
"""
import argparse, json, glob
from pathlib import Path
import numpy as np
from eval.run_eval import load_golden, score_document


def load(dirpath, golden):
    out = {}
    for f in glob.glob(str(Path(dirpath) / "*.json")):
        if f.endswith("summary.json"):
            continue
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        name = d["score"]["document"]
        s = score_document(d["checklist"], golden[name])
        out[name] = s | {"seconds": d["score"].get("seconds"), "tool_calls": d["checklist"].get("tool_calls")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    golden = load_golden()
    runs = {k: load(v, golden) for k, v in (x.split("=", 1) for x in a.dirs)}
    docs = sorted(set.intersection(*(set(r) for r in runs.values())))
    t = np.array([runs[next(iter(runs))][d]["facts_total"] for d in docs])
    F = {k: np.array([r[d]["facts_found"] for d in docs]) for k, r in runs.items()}
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(docs), len(docs)) for _ in range(a.reps)]
    res = {"documents": len(docs), "facts_total": int(t.sum()), "versions": {}, "differences": {}}
    for k, f in F.items():
        boots = [f[i].sum() / t[i].sum() for i in idx]
        acc = sum(runs[k][d]["accepted"] for d in docs); rej = sum(runs[k][d]["rejected"] for d in docs)
        res["versions"][k] = {"fact_recall": round(f.sum() / t.sum(), 3),
                              "ci95": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
                              "verifier_pass_rate": round(acc / (acc + rej), 3), "no_item_docs": sum(runs[k][d]["accepted"] == 0 for d in docs),
                              "median_seconds": round(float(np.median([runs[k][d]["seconds"] for d in docs])), 1)}
    keys = list(F)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            x, y = keys[j], keys[i]
            diffs = [F[x][ii].sum() / t[ii].sum() - F[y][ii].sum() / t[ii].sum() for ii in idx]
            res["differences"][f"{x} - {y}"] = {"diff": round(F[x].sum() / t.sum() - F[y].sum() / t.sum(), 3),
                                                 "ci95": [round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3)],
                                                 "p_positive": round(float(np.mean(np.array(diffs) > 0)), 3)}
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
