import pickle,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
tr=pd.read_csv('data/Training_labels_updated.csv'); COLS=[c for c in tr.columns if c!='sample_id']; sids=tr.sample_id.values; Y=tr[COLS].values.astype(float); n=len(sids)
tids=pd.read_csv('data/sample_submission.csv').sample_id.values
X=np.array([0.002,0.0063,0.02,0.063,0.2,0.63,2,6.3,20,63,200]); LX=np.log10(X)
def Fd(y,d): return np.interp(np.log10(d),LX,y)
def logit(p): p=np.clip(p/100,0.01,0.99); return np.log(p/(1-p))
def sig(x): return 100/(1+np.exp(-x))
E=pd.DataFrame(pickle.load(open('out_eqdino/eqdino.pkl','rb'))); DG=sorted(E.d.unique())
def fmat(ids,test):
    out={}
    for d in DG:
        e=E[(E.test==test)&(E.d==d)]; out[d]=np.stack([np.stack(e[e.sid==s].f.values).astype(np.float32).mean(0) for s in ids])
    return out
FTR=fmat(sids,False); FTE=fmat(tids,True)
EVAL=[2,6.3,20]
def run(idx_tr,Fte,dtrain,alpha,npc):
    Xs=np.vstack([FTR[d][idx_tr] for d in dtrain]); ys=np.concatenate([logit(np.array([Fd(Y[i],d) for i in idx_tr])) for d in dtrain])
    sc=StandardScaler().fit(Xs); A=sc.transform(Xs); p=PCA(npc).fit(A) if npc else None
    A2=p.transform(A) if p else A; m=Ridge(alpha=alpha).fit(A2,ys)
    def pr(Xq): B=sc.transform(Xq); return sig(m.predict(p.transform(B) if p else B))
    return pr
dsets={'dense':DG,'dense<=25':[d for d in DG if d<=25],'sparse':[d for d in DG if min(abs(np.log(d/e)) for e in EVAL)<0.2]}
res=[]
for dn,ds in dsets.items():
    for alpha in [10,100,1000,10000]:
        for npc in [None,20]:
            err=[]
            for i in range(n):
                m=np.arange(n)!=i; pr=run(np.where(m)[0],None,ds,alpha,npc)
                for e in EVAL:
                    d=min(DG,key=lambda x:abs(np.log(x/e))); err.append(abs(pr(FTR[d][[i]])[0]-Y[i,list(X).index(e)]))
            res.append((dn,alpha,npc,round(np.mean(err),2)))
R=pd.DataFrame(res,columns=['dset','alpha','pca','MAE@2/6.3/20']).sort_values('MAE@2/6.3/20'); print(R.head(10).to_string(index=False))
print('closest DG to eval sizes:',[min(DG,key=lambda x:abs(np.log(x/e))) for e in EVAL])
pickle.dump((FTR,FTE,DG),open('eqdino_agg.pkl','wb'))
# fair eval: truth interpolated at the feature sizes; plus ensemble with SAM-based LOO preds
EV2=[2.0,5.657,22.627]
def loo_eq(ds,alpha,npc):
    P=np.zeros((n,len(EV2)))
    for i in range(n):
        m=np.arange(n)!=i; pr=run(np.where(m)[0],None,ds,alpha,npc); P[i]=[pr(FTR[d][[i]])[0] for d in EV2]
    return P
T=np.array([[Fd(Y[i],d) for d in EV2] for i in range(n)])
for ds in ['dense','sparse']:
    P=loo_eq(dsets[ds],1000,20 if ds=='dense' else None); print(ds,'fair MAE',np.abs(P-T).mean().round(2)); pickle.dump(P,open(f'eq_loo_{ds}.pkl','wb'))
