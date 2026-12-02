import sys; sys.path.insert(0,'v2')
from model import *
from sklearn.decomposition import PCA
E,F=load('px1.pkl',1,[0,1]); tm=train_mask(E)
def direct(rungs,alpha,npc,tgt='logit'):
    Xs=np.stack([np.concatenate([F[(tm)&(E.sid.values==s)&(E.rung.values==r)].mean(0) for r in rungs]) for s in SIDS])
    P=np.zeros_like(Y)
    for st in set(SITE.values()):
        te=np.array([SITE[s]==st for s in SIDS]); sc=StandardScaler().fit(Xs[~te]); A=sc.transform(Xs[~te]); B=sc.transform(Xs[te])
        if npc: p=PCA(npc).fit(A); A=p.transform(A); B=p.transform(B)
        m=Ridge(alpha=alpha).fit(A,logit(Y[~te]) if tgt=='logit' else Y[~te]); P[te]=sig(m.predict(B)) if tgt=='logit' else m.predict(B)
    return emd(Y,mono(P))
for rungs in [[0],[2],[0,2,4]]:
    for alpha in [100,1000,10000]:
        for tgt in ['logit','raw']:
            e=direct(rungs,alpha,None,tgt); print(rungs,alpha,tgt,e.mean().round(2),np.median(e).round(2))
# knn-ish baseline: predict mean of train curves (out of site)
P=np.stack([Y[[SITE[t]!=SITE[s] for t in SIDS]].mean(0) for s in SIDS]); print('site-out mean curve',emd(Y,P).mean().round(2))
P=np.stack([np.median(Y[[SITE[t]!=SITE[s] for t in SIDS]],0) for s in SIDS]); print('site-out median curve',emd(Y,P).mean().round(2))
