from pathlib import Path
import json, itertools, numpy as np, collections, math
d=json.load(open(Path(__file__).with_name('v1_grid_results.json'), encoding='utf-8'))
MAIN={'nlpai-lab/KURE-v1':'KURE','BAAI/bge-m3':'bge-m3','dragonkue/BGE-m3-ko':'BGE-ko','Qwen/Qwen3-Embedding-0.6B':'Qwen3E'}
rows=[]
for r in d.values():
    o=r['overrides']
    if o['embedding.model'] not in MAIN: continue
    rows.append(dict(emb=MAIN[o['embedding.model']],llm='exaone' if 'exaone' in o['llm.model'] else 'qwen',strat=o['chunk.strategy'],size=int(o['chunk.size']),k=int(o['retriever.k']),bm25=bool(o['retriever.use_bm25']),acc=r['substring'],mrr=r['mrr'],hit=r['hit@k'],lat=r['latency'],label=r['label']))
print('main grid runs',len(rows))
F={'emb':['KURE','bge-m3','BGE-ko','Qwen3E'],'llm':['exaone','qwen'],'strat':['recursive','section'],'size':[500,1000,1500,2000],'k':[4,6,8],'bm25':[False,True]}
full=list(itertools.product(*F.values())); assert len(full)==384
idx={tuple(r[f] for f in F):r for r in rows}; assert len(idx)==384
def X(cfg):
    v=[1.0]
    for (f,levels),x in zip(F.items(),cfg):
        for l in levels[1:]: v.append(1.0 if x==l else 0.0)
    return v
XF=np.array([X(c) for c in full]); p=XF.shape[1]
Y={m:np.array([idx[c][m] for c in full]) for m in ['acc','mrr']}
out={}
for m in ['acc','mrr']:
    y=Y[m]; best=y.max(); order=np.argsort(-y)
    me={f:{str(l):round(float(np.mean([idx[c][m] for c in full if c[i]==l])),3) for l in F[f]} for i,f in enumerate(F)}
    out[m]=dict(best=float(best),n_at_best=int((y==best).sum()),top_cfgs=[dict(zip(F,map(str,full[i])))|{'v':float(y[i])} for i in order[:5]],main_effects=me)
# Wilson CI for acc (n=50)
def wilson(phat,n=50,z=1.96):
    c=phat*n; den=1+z*z/n; ctr=(phat+z*z/(2*n))/den; h=z*math.sqrt(phat*(1-phat)/n+z*z/(4*n*n))/den; return ctr-h,ctr+h
acc=Y['acc']; b=acc.max(); lo,hi=wilson(b)
out['acc']['best_ci95']=[round(lo,3),round(hi,3)]
out['acc']['n_within_ci_of_best']=int((acc>=lo).sum())
# Designs
rng=np.random.default_rng(0)
def doptimal(n,iters=60,seed=0):
    r=np.random.default_rng(seed); S=list(r.choice(384,n,replace=False))
    def ld(S):
        M=XF[S].T@XF[S]+1e-6*np.eye(p); s,v=np.linalg.slogdet(M); return v if s>0 else -1e9
    cur=ld(S)
    for _ in range(iters):
        improved=False
        for i in range(n):
            for j in r.choice(384,40,replace=False):
                if j in S: continue
                T=S.copy(); T[i]=j; v=ld(T)
                if v>cur+1e-9: S,cur,improved=T,v,True
        if not improved: break
    return S
def evaluate(S,m):
    y=Y[m]; beta,*_=np.linalg.lstsq(XF[S],y[S],rcond=None); pred=XF@beta
    pick=int(np.argmax(pred)); true=y[pick]; rank=int((y>true).sum())+1
    within=bool(true>=wilson(y.max())[0]) if m=='acc' else None
    return dict(true=float(true),regret=float(y.max()-true),rank=rank,within_ci=within,pick=dict(zip(F,map(str,full[pick]))))
res={}
for n in [24,36]:
    for m in ['acc','mrr']:
        D=[evaluate(doptimal(n,seed=s),m) for s in range(20)]
        R=[evaluate(list(rng.choice(384,n,replace=False)),m) for _ in range(500)]
        res[f'{m}_n{n}']=dict(
          doptimal=dict(mean_regret=round(np.mean([x['regret'] for x in D]),4),median_rank=float(np.median([x['rank'] for x in D])),share_within_ci=(np.mean([x['within_ci'] for x in D]) if m=='acc' else None),example=D[0]),
          random=dict(mean_regret=round(np.mean([x['regret'] for x in R]),4),median_rank=float(np.median([x['rank'] for x in R])),share_within_ci=(np.mean([x['within_ci'] for x in R]) if m=='acc' else None)))
out['designs']=res
json.dump(out,open(str(Path(__file__).with_name('doe_result.json')),'w'),ensure_ascii=False,indent=1)
print(json.dumps(out,ensure_ascii=False,indent=1)[:6000])

# --- 2요인 교호작용 모델 (청크 크기 x k = 컨텍스트 길이, 전략 x 크기)
INTER=[('size','k'),('strat','size'),('strat','k'),('size','bm25'),('k','bm25'),('llm','size'),('llm','k')]
names=list(F)
def X2(cfg):
    v=X(cfg); base={}
    for (f,levels),x in zip(F.items(),cfg): base[f]=[1.0 if x==l else 0.0 for l in levels[1:]]
    for a,b in INTER:
        for u in base[a]:
            for w in base[b]: v.append(u*w)
    return v
XF2=np.array([X2(c) for c in full]); p2=XF2.shape[1]; print('params with interactions',p2)
def dopt2(n,seed):
    r=np.random.default_rng(seed); S=list(r.choice(384,n,replace=False))
    def ld(S):
        s,v=np.linalg.slogdet(XF2[S].T@XF2[S]+1e-6*np.eye(p2)); return v
    cur=ld(S)
    for _ in range(40):
        imp=False
        for i in range(n):
            for j in r.choice(384,40,replace=False):
                if j in S: continue
                T=S.copy(); T[i]=j; v=ld(T)
                if v>cur+1e-9: S,cur,imp=T,v,True
        if not imp: break
    return S
def ev2(S,m):
    y=Y[m]; beta,*_=np.linalg.lstsq(XF2[S],y[S],rcond=None); pred=XF2@beta
    top=np.argsort(-pred)[:3]; pick=int(top[0]); true=y[pick]
    return dict(true=float(true),regret=float(y.max()-true),rank=int((y>true).sum())+1,within_ci=bool(true>=wilson(y.max())[0]),pick=dict(zip(F,map(str,full[pick]))),best_of_top3=float(max(y[t] for t in top)))
res2={}
for n in [36,40,48]:
    D=[ev2(dopt2(n,s),'acc') for s in range(20)]
    R=[ev2(list(rng.choice(384,n,replace=False)),'acc') for _ in range(300)]
    res2[n]=dict(doptimal=dict(mean_true=round(np.mean([x['true'] for x in D]),3),mean_regret=round(np.mean([x['regret'] for x in D]),3),median_rank=float(np.median([x['rank'] for x in D])),share_within_ci=float(np.mean([x['within_ci'] for x in D])),top3_best_mean=round(np.mean([x['best_of_top3'] for x in D]),3),picks=collections.Counter(json.dumps(x['pick']) for x in D).most_common(3)),
                 random=dict(mean_true=round(np.mean([x['true'] for x in R]),3),median_rank=float(np.median([x['rank'] for x in R])),share_within_ci=float(np.mean([x['within_ci'] for x in R]))))
out['interaction_designs_acc']=res2
json.dump(out,open(str(Path(__file__).with_name('doe_result.json')),'w'),ensure_ascii=False,indent=1)
print(json.dumps(res2,ensure_ascii=False,indent=1))
