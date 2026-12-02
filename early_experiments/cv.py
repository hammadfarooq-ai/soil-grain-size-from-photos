import pickle, numpy as np, pandas as pd, itertools, warnings, sys; warnings.filterwarnings('ignore')
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
META,ROWS=pickle.load(open(sys.argv[1] if len(sys.argv)>1 else 'out_feats/feats.pkl','rb'))
tr=pd.read_csv('data/Training_labels_updated.csv'); COLS=[c for c in tr.columns if c!='sample_id']
X=np.array([0.002,0.0063,0.02,0.063,0.2,0.63,2,6.3,20,63,200]); DL=np.diff(np.log10(X))
def emd(y,p): e=np.abs(y-p); return ((e[:,1:]+e[:,:-1])/2*DL).sum(1)
def mono(p): p=np.clip(p,0,100); p=np.maximum.accumulate(p,axis=1); p[:,-1]=100; return p
df=pd.DataFrame(ROWS); df=df[~df.test].reset_index(drop=True)
sids=tr.sample_id.values; Y=tr[COLS].values.astype(float); n=len(sids)
GROUPS={k:k for k in ['hand_ps','hand_gr','hand_col','cnx_s1','cnx_s2','dino_s1','dino_s2']}
def imgmat(keys): return np.hstack([np.stack(df[k].values) for k in keys])
def sampmat(M): return np.stack([M[df.sid.values==s].mean(0) for s in sids])
FS={'ps':['hand_ps'],'gr':['hand_gr'],'col':['hand_col'],'hand':['hand_ps','hand_gr','hand_col'],'ps+gr':['hand_ps','hand_gr'],
    'cnx1':['cnx_s1'],'cnx2':['cnx_s2'],'cnx12':['cnx_s1','cnx_s2'],'dino1':['dino_s1'],'dino2':['dino_s2'],'dino12':['dino_s1','dino_s2'],
    'hand+cnx12':['hand_ps','hand_gr','hand_col','cnx_s1','cnx_s2'],'hand+dino12':['hand_ps','hand_gr','hand_col','dino_s1','dino_s2']}
def m_ridge(a):
    def f(Xt,Yt,Xv):
        sc=StandardScaler().fit(Xt); return Ridge(alpha=a).fit(sc.transform(Xt),Yt).predict(sc.transform(Xv))
    return f
def m_knn(k,pca=None):
    def f(Xt,Yt,Xv):
        sc=StandardScaler().fit(Xt); A=sc.transform(Xt); B=sc.transform(Xv)
        if pca: p=PCA(min(pca,len(A)-1)).fit(A); A=p.transform(A); B=p.transform(B)
        d=((B[:,None,:]-A[None])**2).sum(-1)**.5; idx=np.argsort(d,1)[:,:k]; w=1/(np.take_along_axis(d,idx,1)+1e-6)
        return (Yt[idx]*w[...,None]).sum(1)/w.sum(1,keepdims=True)
    return f
def m_pls(c):
    def f(Xt,Yt,Xv):
        sc=StandardScaler().fit(Xt); return PLSRegression(c,scale=False).fit(sc.transform(Xt),Yt).predict(sc.transform(Xv))
    return f
MODELS={**{f'ridge{a}':m_ridge(a) for a in [1,10,100,1000,10000]},**{f'knn{k}':m_knn(k) for k in [3,5,8]},**{f'pls{c}':m_pls(c) for c in [1,2,3,5]}}
def loo(fn,Xs):
    P=np.zeros_like(Y)
    for i in range(n):
        m=np.arange(n)!=i; P[i]=fn(Xs[m],Y[m][:, :],Xs[[i]])[0]
    return emd(Y,mono(P)).mean(), P
def loo_img(fn,Mi):
    P=np.zeros_like(Y); ys=np.stack([Y[list(sids).index(s)] for s in df.sid])
    for i,s in enumerate(sids):
        m=df.sid.values!=s; P[i]=fn(Mi[m],ys[m],Mi[~m]).mean(0)
    return emd(Y,mono(P)).mean(), P
res=[('mean','-',emd(Y,np.tile(Y.mean(0),(n,1))).mean()),('median','-',emd(Y,mono(np.tile(np.median(Y,0),(n,1)))).mean())]
# LOO for mean baseline properly
Pm=np.stack([Y[np.arange(n)!=i].mean(0) for i in range(n)]); res.append(('loo-mean','-',emd(Y,Pm).mean()))
Pmd=np.stack([np.median(Y[np.arange(n)!=i],0) for i in range(n)]); res.append(('loo-median','-',emd(Y,mono(Pmd)).mean()))
PRED={}
for fs,keys in FS.items():
    Mi=imgmat(keys); Xs=sampmat(Mi)
    for mn,fn in MODELS.items():
        s,P=loo(fn,Xs); res.append((fs,mn,s)); PRED[(fs,mn)]=P
        if mn.startswith(('ridge','pls')):
            s2,P2=loo_img(fn,Mi); res.append((fs,mn+'_img',s2)); PRED[(fs,mn+'_img')]=P2
R=pd.DataFrame(res,columns=['feats','model','emd']).sort_values('emd')
print(R.head(40).to_string(index=False)); print(R.groupby('feats').emd.min().sort_values().to_string())
pickle.dump((R,PRED),open('cv_res.pkl','wb'))
