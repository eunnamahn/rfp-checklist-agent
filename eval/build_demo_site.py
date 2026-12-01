"""저장된 평가 결과로 정적 데모 페이지를 만든다. API 호출이나 키가 필요 없어서 공개 호스팅에 그대로 올릴 수 있다.

    python -m eval.build_demo_site --results eval/results_v3 --compare eval/comparison.json -o site/index.html
"""
import argparse, glob, json, re
from pathlib import Path
from agent.render_html import CSS
from agent.schema import CATEGORIES

PAGE = """<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RFP 입찰 준비 체크리스트 에이전트 · 데모</title><style>__CSS__
.wrap{display:grid;grid-template-columns:300px 1fr;min-height:100vh}
aside{background:#fff;border-right:1px solid var(--line);padding:20px 14px;position:sticky;top:0;height:100vh;overflow:auto}
aside h1{font-size:17px;margin:0 0 4px}aside p{font-size:12px;color:var(--soft);margin:0 0 14px}
.doc{display:block;width:100%;text-align:left;border:1px solid transparent;background:none;border-radius:8px;padding:8px 10px;font:inherit;font-size:13px;cursor:pointer;color:var(--ink)}
.doc:hover{background:var(--bg)}.doc.on{background:#eaf1fb;border-color:#c9daf2}.doc small{display:block;color:var(--soft);font-size:11px}
.tabs{display:flex;gap:6px;margin:0 0 12px}.tab{border:1px solid var(--line);background:#fff;border-radius:999px;padding:4px 12px;font:inherit;font-size:12px;cursor:pointer}.tab.on{background:var(--acc);color:#fff;border-color:var(--acc)}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{border-top:1px solid var(--line);padding:8px 6px;text-align:left}th{color:var(--soft);font-weight:500}
.barbox{width:220px;background:var(--bg);border-radius:5px}.bar{height:10px;border-radius:5px;background:var(--acc)}.bar.base{background:#9aa6b8}
.gh{font-size:12px}a{color:var(--acc)}
@media(max-width:800px){.wrap{grid-template-columns:1fr}aside{position:static;height:auto}}
</style></head><body><div class="wrap"><aside>
<h1>RFP 체크리스트 에이전트</h1><p>저장된 평가 결과로 만든 데모입니다(claude-haiku-5-5, v3). 실시간 호출은 하지 않습니다. <a class="gh" href="https://github.com/eunnamahn/rfp-checklist-agent">GitHub</a></p>
<div class="tabs"><button class="tab on" id="t-sum">결과 요약</button></div>
<div id="list"></div></aside><main id="view"></main></div>
<script>
const DATA=__DATA__, CMP=__CMP__, CATS=__CATS__;
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function summary(){
  const v=CMP.versions, d=CMP.differences, names={baseline:'에이전트 없이 LLM 한 번',v1:'에이전트 v1',v2:'에이전트 v2',v3:'에이전트 v3'};
  let rows=Object.keys(names).filter(k=>v[k]).map(k=>`<tr><td>${names[k]}</td><td><b>${v[k].fact_recall.toFixed(2)}</b></td><td>${v[k].ci95[0].toFixed(2)}–${v[k].ci95[1].toFixed(2)}</td><td><div class="barbox"><div class="bar ${k=='baseline'?'base':''}" style="width:${v[k].fact_recall*100}%"></div></div></td><td>${v[k].no_item_docs}</td><td>${v[k].verifier_pass_rate.toFixed(2)}</td><td>${v[k].median_seconds}초</td></tr>`).join('');
  const x=d['v3 - baseline'];
  return `<h1>평가 결과 요약</h1><p class="sub">입찰메이트 골든셋 문서 ${CMP.documents}개, 정답 사실 ${CMP.facts_total}개. 같은 채점 규칙, 문서 단위 부트스트랩 95% 구간.</p>
  <div class="stats"><div class="stat"><b>0.43 → 0.57</b>사실 회수율, 에이전트 없음 → v3</div><div class="stat"><b>+${x.diff.toFixed(2)}</b>차이 (95% 구간 +${x.ci95[0].toFixed(2)} ~ +${x.ci95[1].toFixed(2)})</div><div class="stat"><b>6 → 0</b>항목 0개로 끝난 문서, v1 → v2</div></div>
  <section><table><tr><th>버전</th><th>사실 회수율</th><th>95% 구간</th><th></th><th>0개 문서</th><th>검증 통과율</th><th>시간</th></tr>${rows}</table></section>
  <section><h2>읽는 법</h2><p class="note">v1은 6개 문서에서 도구 없이 글로만 답하다 단계를 다 써서 비교 기준과 차이가 없었습니다. 매 단계 도구 호출을 강제한 v2부터 비교 기준보다 높아졌고, v3는 꼭 확인할 항목 목록과 도구 동시 호출을 더했습니다. v2, v3는 앞 결과를 보고 같은 문서로 다시 쟀으므로 처음 보는 문서에서는 차이가 줄 수 있습니다. 원문에 없는 인용은 검증기가 모두 걸렀고, 문서에 없는 정보를 지어낸 항목은 사람이 확인해 0건입니다.</p></section>
  <p class="note">왼쪽에서 문서를 고르면 그 RFP로 만든 체크리스트를 볼 수 있습니다.</p>`;
}
function checklist(r){
  const cl=r.checklist, s=r.score, items=cl.items, rej=cl.rejected;
  let h=`<h1>입찰 준비 체크리스트</h1><p class="sub">${esc(cl.document)}</p><div class="stats">
  <div class="stat"><b>${items.length}</b>항목</div><div class="stat"><b>${rej.length}</b>검증에서 걸러짐</div><div class="stat"><b>${new Set(items.map(i=>i.category)).size}/${CATS.length}</b>분류</div><div class="stat"><b>${cl.tool_calls}</b>도구 호출</div><div class="stat"><b>${s.facts_found}/${s.facts_total}</b>골든셋 사실</div></div>`;
  for(const c of CATS){const its=items.filter(i=>i.category==c);
    h+=`<section><h2>${esc(c)} <small>${its.length}</small></h2>`+(its.length?its.map(i=>`<div class="item"><div class="chk"></div><div><div class="what">${esc(i.item)}<span class="page">${i.page}쪽</span></div><div class="quote">“${esc(i.evidence_quote)}”</div></div></div>`).join(''):'<p class="empty">문서에서 근거를 찾지 못함</p>')+`</section>`;}
  if(rej.length) h+=`<section class="rej"><h2>검증기가 걸러 낸 항목 <small>${rej.length}</small></h2><p class="note">인용문이 그 쪽 원문에 없거나, 항목의 숫자가 인용문에 없어서 넣지 않은 것들입니다.</p>`+rej.map(x=>`<div class="item"><div></div><div><div class="what">${esc(x.item)}</div><div class="reason">${esc(x.reason)}</div></div></div>`).join('')+`</section>`;
  return h;
}
const view=document.getElementById('view'), list=document.getElementById('list');
function show(i){document.querySelectorAll('.doc,.tab').forEach(b=>b.classList.remove('on'));
  if(i<0){document.getElementById('t-sum').classList.add('on');view.innerHTML=summary();}
  else{document.querySelectorAll('.doc')[i].classList.add('on');view.innerHTML=checklist(DATA[i]);}
  view.scrollTop=0;window.scrollTo(0,0);}
DATA.forEach((r,i)=>{const b=document.createElement('button');b.className='doc';
  b.innerHTML=`${esc(r.checklist.document.replace(/\\.(hwp|pdf)$/,''))}<small>사실 ${r.score.facts_found}/${r.score.facts_total} · 항목 ${r.checklist.items.length}</small>`;b.onclick=()=>show(i);list.appendChild(b);});
document.getElementById('t-sum').onclick=()=>show(-1);
const q=new URLSearchParams(location.search).get('doc'); show(q===null?-1:+q);
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--compare", required=True); ap.add_argument("-o", "--out", default="site/index.html")
    a = ap.parse_args()
    data = []
    for f in sorted(glob.glob(str(Path(a.results) / "*.json"))):
        if f.endswith("summary.json"):
            continue
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        data.append({"checklist": {k: d["checklist"][k] for k in ("document", "items", "rejected", "tool_calls")}, "score": {k: d["score"][k] for k in ("facts_found", "facts_total")}})
    # 공개 데모라서 RFP에 적힌 담당자 전화번호와 이메일은 가린다
    phone = re.compile(r"\(?0\d{1,2}\)?[-.\s]?\d{3,4}[-.\s]?\d{4}"); mail = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
    def mask(t): return mail.sub("(이메일 가림)", phone.sub("(전화번호 가림)", t))
    for d in data:
        for key in ("items", "rejected"):
            for it in d["checklist"][key]:
                for f in ("item", "evidence_quote"):
                    if f in it: it[f] = mask(it[f])
    cmp_ = json.loads(Path(a.compare).read_text(encoding="utf-8"))
    j = lambda o: json.dumps(o, ensure_ascii=False).replace("</", "<\\/")
    html = PAGE.replace("__CSS__", CSS).replace("__DATA__", j(data)).replace("__CMP__", j(cmp_)).replace("__CATS__", j(CATEGORIES))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(html, encoding="utf-8"); print(a.out, len(html))


if __name__ == "__main__":
    main()
