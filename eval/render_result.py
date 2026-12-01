"""저장된 평가 결과(json)를 결과 화면 HTML로 만든다. API 호출 없음.

    python -m eval.render_result eval/results_v3/<문서>.json -o demo.html
"""
import argparse, json
from pathlib import Path
from agent.render_html import render_html

ap = argparse.ArgumentParser()
ap.add_argument("result"); ap.add_argument("-o", "--out", default="demo.html")
a = ap.parse_args()
d = json.loads(Path(a.result).read_text(encoding="utf-8"))
s = d.get("score", {})
stats = {"골든셋 사실": f"{s['facts_found']}/{s['facts_total']}"} if s else None
Path(a.out).write_text(render_html(d["checklist"], stats=stats), encoding="utf-8")
print(a.out)
