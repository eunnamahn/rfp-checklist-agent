"""체크리스트를 한 장짜리 HTML로 그린다. API의 결과 화면과 저장된 평가 결과의 데모 페이지에 같이 쓴다."""
from __future__ import annotations

import html

from .schema import CATEGORIES

CSS = """
:root{--ink:#1d2433;--soft:#5b6476;--line:#e3e6ec;--bg:#f7f8fa;--acc:#1f4e8c;--ok:#1d7a4a;--bad:#a23b2a}
*{box-sizing:border-box}body{margin:0;font-family:"Pretendard","Apple SD Gothic Neo","Malgun Gothic",system-ui,sans-serif;color:var(--ink);background:var(--bg);line-height:1.55}
main{max-width:980px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:22px;margin:0 0 4px}.sub{color:var(--soft);font-size:14px;margin:0 0 20px}
.stats{display:flex;gap:10px;flex-wrap:wrap;margin:0 0 24px}.stat{background:#fff;border:1px solid var(--line);border-radius:10px;padding:10px 14px;font-size:13px;color:var(--soft)}
.stat b{display:block;font-size:20px;color:var(--ink)}
section{background:#fff;border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin:0 0 14px}
h2{font-size:16px;margin:0 0 10px;color:var(--acc)}h2 small{color:var(--soft);font-weight:400}
.item{display:grid;grid-template-columns:22px 1fr;gap:8px;padding:10px 0;border-top:1px solid var(--line)}.item:first-of-type{border-top:0}
.chk{width:16px;height:16px;border:2px solid var(--acc);border-radius:4px;margin-top:4px}
.what{font-weight:600}.quote{margin:4px 0 0;padding:6px 10px;border-left:3px solid var(--line);color:var(--soft);font-size:13px;background:var(--bg)}
.page{display:inline-block;font-size:12px;color:var(--acc);border:1px solid var(--acc);border-radius:999px;padding:0 8px;margin-left:6px;font-weight:500}
.empty{color:var(--soft);font-size:14px}
.rej .what{font-weight:500;color:var(--soft);text-decoration:line-through}.reason{color:var(--bad);font-size:13px;margin-top:2px}
.note{font-size:13px;color:var(--soft)}
"""


def _e(s) -> str:
    return html.escape(str(s))


def render_html(cl: dict, title_extra: str = "", stats: dict | None = None) -> str:
    items = cl.get("items", [])
    rejected = cl.get("rejected", [])
    st = {"항목": len(items), "검증에서 걸러짐": len(rejected), "분류": f"{len({i['category'] for i in items})}/{len(CATEGORIES)}",
          "도구 호출": cl.get("tool_calls", "-")}
    if stats:
        st.update(stats)
    out = [f"<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
           f"<title>입찰 준비 체크리스트</title><style>{CSS}</style></head><body><main>",
           "<h1>입찰 준비 체크리스트</h1>",
           f"<p class='sub'>{_e(cl.get('document',''))}{_e(title_extra)}</p>",
           "<div class='stats'>" + "".join(f"<div class='stat'><b>{_e(v)}</b>{_e(k)}</div>" for k, v in st.items()) + "</div>"]
    for cat in CATEGORIES:
        its = [i for i in items if i["category"] == cat]
        out.append(f"<section><h2>{_e(cat)} <small>{len(its)}</small></h2>")
        if not its:
            out.append("<p class='empty'>문서에서 근거를 찾지 못함</p>")
        for it in its:
            out.append("<div class='item'><div class='chk'></div><div>"
                       f"<div class='what'>{_e(it['item'])}<span class='page'>{_e(it['page'])}쪽</span></div>"
                       f"<div class='quote'>“{_e(it['evidence_quote'])}”</div></div></div>")
        out.append("</section>")
    if rejected:
        out.append(f"<section class='rej'><h2>검증기가 걸러 낸 항목 <small>{len(rejected)}</small></h2>"
                   "<p class='note'>인용문이 그 쪽 원문에 없거나, 항목의 숫자가 인용문에 없어서 체크리스트에 넣지 않은 것들입니다.</p>")
        for r in rejected:
            out.append("<div class='item'><div></div><div>"
                       f"<div class='what'>{_e(r['item'])}</div><div class='reason'>{_e(r['reason'])}</div></div></div>")
        out.append("</section>")
    out.append("</main></body></html>")
    return "".join(out)
