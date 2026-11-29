"""Checagens POS HOC (definidas depois de ver os resultados da v2). Rodar na raiz: python posthoc.py"""
import itertools
import numpy as np
import pandas as pd
d=pd.read_csv('results_v2/tables/instances.csv.gz')
d['usa']=np.where(d.rel_base>d.rel_motif,'base','motivo'); d['gapf']=d.fid_plus-d.fid_minus
d['certo']=(d.pred==d.y)
K=['bias','model_seed']; E=['GNNExplainer','PGExplainer','IntegratedGradients','Saliency']
rng=np.random.default_rng(0)
def ci(v):
    v=np.asarray(v,float); v=v[~np.isnan(v)]
    b=v[rng.integers(len(v),size=(2000,len(v)))].mean(1)
    return f"{v.mean():+.3f} [{np.quantile(b,.025):+.3f};{np.quantile(b,.975):+.3f}] n={len(v)}"
def taub(a,b):
    s=0;na=0;nb=0
    for i,j in itertools.combinations(range(len(a)),2):
        x=np.sign(a[i]-a[j]);y=np.sign(b[i]-b[j]); s+=x*y; na+=x!=0; nb+=y!=0
    return s/np.sqrt(na*nb) if na and nb else np.nan
def h1(s,MIN=15,label=''):
    n=s.drop_duplicates(K+['graph']).groupby(K+['usa']).size().unstack(fill_value=0)
    n=n.reindex(columns=['base','motivo'],fill_value=0); v=n[(n>=MIN).all(axis=1)].index
    if len(v)<2: print(label,'poucos modelos',len(v)); return
    per=s.set_index(K).loc[v].reset_index().groupby(K+['usa','explainer'])[['fid_plus','fid_minus','auroc','precision_k','gapf']].mean()
    diff=[]
    for k in v:
        t={}
        for u in ('base','motivo'):
            m=per.loc[(*k,u)].loc[E]
            f=[m.fid_plus.values,-m.fid_minus.values]; r=[m.auroc.values,m.precision_k.values]
            t[u]=np.nanmean([taub(a,b) for a in f for b in r])
        diff.append((t['base'],t['motivo'],t['base']-t['motivo']))
    diff=np.array(diff)
    print(f"H1 {label}: motivo {diff[:,1].mean():+.2f} base {diff[:,0].mean():+.2f} dif {ci(diff[:,2])}")
    a=per.auroc.unstack('usa'); a=(a.base-a.motivo).unstack('explainer')
    print(f"H2 {label}: {ci(a.IntegratedGradients-a.Saliency)}")
    return per
per=h1(d,label='principal')
print("\nFid+ menos Fid- por grupo (média nos modelos válidos), e contra o aleatório")
g=per.gapf.unstack('explainer'); print(g.groupby('usa').mean().round(4).T)
for u in ('base','motivo'):
    x=g.xs(u,level='usa')
    for e in E: print(u,e,'- Random',ci(x[e]-x.Random))
    print(u,'IG - Saliency',ci(x.IntegratedGradients-x.Saliency))
u=d.drop_duplicates(K+['graph'])
print("\nusa x acerto\n",pd.crosstab(u.usa,u.certo)); print("usa x pred==base\n",pd.crosstab(u.usa,u.pred==u.base_id)); print(u.groupby('usa')[['rel_base','rel_motif']].mean())
h1(d[d.certo],label='só acertos'); h1(d[~d.certo],label='só erros'); h1(d[~d.certo],5,'só erros MIN5')
m=(d.rel_base-d.rel_motif).abs()
h1(d[m>0.1],label='margem>0.1'); h1(d[m>0.3],label='margem>0.3'); h1(d,30,'MIN30'); h1(d,5,'MIN5')
h1(d[d.bias>=0.84],label='b>=0.85'); h1(d[d.bias<0.84],label='b<0.85')
# IG com sinal x |IG|
def auc(s,y):
    r=pd.Series(s).rank().values; p=y.sum(); return (r[y].sum()-p*(p+1)/2)/(p*(len(y)-p))
rows=[]
for (b,ms),gm in u.groupby(K):
    z=np.load(f"results_v2/scores/b{b:.3f}_GCN_s{ms}.npz")
    off=np.concatenate([[0],np.cumsum(z['n_edges'])]); reg=z['region']; ig=z['IntegratedGradients_0']; sal=z['Saliency_0']
    for r in gm.itertuples():
        sl=slice(off[r.graph],off[r.graph+1]); y=reg[sl]==1; s=ig[sl]
        rows.append((b,ms,r.usa,auc(s,y),auc(np.abs(s),y),auc(sal[sl],y),(s[y]<0).mean(),(s[~y]<0).mean()))
R=pd.DataFrame(rows,columns=K+['usa','IG','absIG','Sal','neg_motivo','neg_resto'])
n=u.groupby(K+['usa']).size().unstack(fill_value=0); v=n[(n>=15).all(axis=1)].index
p=R.set_index(K).loc[v].reset_index().groupby(K+['usa'])[['IG','absIG','Sal','neg_motivo','neg_resto']].mean()
print("\nIG com sinal x |IG|\n",p.groupby('usa').mean().round(3))
a=p.unstack('usa')
for c in ['IG','absIG','Sal']: print(c,'dif',ci(a[(c,'base')]-a[(c,'motivo')]))
print('modelos válidos por b',pd.Series([k[0] for k in v]).value_counts().sort_index().to_dict())
