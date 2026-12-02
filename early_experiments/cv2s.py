import pickle, numpy as np, pandas as pd, warnings, sys; warnings.filterwarnings('ignore')
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
import os
F2=pickle.load(open(os.environ.get('FEATS','out_feats3/feats3.pkl'),'rb')); SC=F2['SC']; df=pd.DataFrame(F2['ROWS'])
tr=pd.read_csv('data/Training_labels_updated.csv'); COLS=[c for c in tr.columns if c!='sample_id']
X=np.array([0.002,0.0063,0.02,0.063,0.2,0.63,2,6.3,20,63,200]); DL=np.diff(np.log10(X))
def emd(y,p): e=np.abs(y-p); return ((e[:,1:]+e[:,:-1])/2*DL).sum(1)
def mono(p): p=np.clip(p,0,100); p=np.maximum.accumulate(p,axis=1); p[:,-1]=100; return p
sids=tr.sample_id.values; Y=tr[COLS].values.astype(float); n=len(sids)
ss=pd.read_csv('data/sample_submission.csv'); tids=ss.sample_id.values
CURVES=[c for c in df.columns if c.startswith(('bg_','bgo_','gg_','ps_cum','ab_','ad_','ef'))]
SCAL=['ps_logtot','grad_0.5','grad_1','grad_2','grad_4']
def agg(ids,test):
    d=df[df.test==test]; out={}
    for c in CURVES+['color']: out[c]=np.stack([np.stack(d[d.sid==s][c].values).mean(0) for s in ids])
    for c in SCAL: out[c]=np.array([d[d.sid==s][c].mean() for s in ids])
    return out
A=agg(sids,False); AT=agg(tids,True)
lsc=np.log(SC)
def at_scale(curve,d):  # interpolate curve (n x len(SC)) at diameter d (log), clamp
    return np.array([np.interp(np.log(d),lsc,row) for row in curve])
MULT=[1/8,1/4,1/2,1,2]
def scale_feats(A,d,curves):
    return np.column_stack([at_scale(A[c],d*m) for c in curves for m in MULT])
COARSE=[0.63,2,6.3,20,63]; CI={0.63:5,2:6,6.3:7,20:8,63:9}
def logit(p): p=np.clip(p/100,0.01,0.99); return np.log(p/(1-p))
def sig(z): return 100/(1+np.exp(-z))
def coarse_fit_pred(Atr,Ytr,Ate,curves,alpha,use_d=True):
    Xs=[];ys=[]
    for d in COARSE:
        f=scale_feats(Atr,d,curves); 
        if use_d: f=np.column_stack([f,np.full(len(f),np.log10(d))])
        Xs.append(f); ys.append(logit(Ytr[:,CI[d]]))
    Xs=np.vstack(Xs); ys=np.concatenate(ys); sc=StandardScaler().fit(Xs); m=Ridge(alpha=alpha).fit(sc.transform(Xs),ys)
    out={}
    for d in COARSE:
        f=scale_feats(Ate,d,curves)
        if use_d: f=np.column_stack([f,np.full(len(f),np.log10(d))])
        out[d]=sig(m.predict(sc.transform(f)))
    return out
def fine_ratio(Atr,Ytr,Ate,mode,k=5):
    R=Ytr[:,:6]/np.maximum(Ytr[:,[6]],1)  # F(d)/F(2mm) for d<=0.63
    if mode=='median': return np.tile(np.median(R,0),(len(Ate['color']),1))
    Xtr=np.column_stack([Atr['color'],scale_feats(Atr,1,['gg_o','gg_c','ps_cum'])]); Xte=np.column_stack([Ate['color'],scale_feats(Ate,1,['gg_o','gg_c','ps_cum'])])
    sc=StandardScaler().fit(Xtr); a=sc.transform(Xtr); b=sc.transform(Xte)
    if mode=='knn':
        dd=((b[:,None]-a[None])**2).sum(-1)**.5; idx=np.argsort(dd,1)[:,:k]; w=1/(np.take_along_axis(dd,idx,1)+1e-6); return (R[idx]*w[...,None]).sum(1)/w.sum(1,keepdims=True)
    if mode=='ridge': return np.clip(Ridge(alpha=k).fit(a,R).predict(b),0,1.2)
def full_pred(Atr,Ytr,Ate,curves,alpha,fmode,fk,use_d=True):
    c=coarse_fit_pred(Atr,Ytr,Ate,curves,alpha,use_d); nte=len(Ate['color'])
    P=np.zeros((nte,11)); P[:,10]=100
    for d in [2,6.3,20,63]: P[:,CI[d]]=c[d]
    r=fine_ratio(Atr,Ytr,Ate,fmode,fk); P[:,:6]=r*P[:,[6]]
    return mono(P), c[0.63]
def sub(A,idx): return {k:v[idx] for k,v in A.items()}
def loo(curves,alpha,fmode,fk,use_d=True):
    P=np.zeros_like(Y)
    for i in range(n):
        m=np.arange(n)!=i; P[i]=full_pred(sub(A,m),Y[m],sub(A,[i]),curves,alpha,fmode,fk,use_d)[0][0]
    return emd(Y,P), P
if __name__=='__main__':
    CS={'ab':['ab_0.0','ab_0.03'],'ad':['ad_0.0','ad_0.03'],'abd':['ab_0.0','ab_0.03','ad_0.0','ad_0.03'],'ef':['ef1','ef2'],'abd+ef':['ab_0.0','ab_0.03','ad_0.0','ad_0.03','ef1','ef2'],
        'abd+bg':['ab_0.0','ab_0.03','ad_0.0','ad_0.03','bg_0.0','bg_0.03','bg_0.06','bg_dark'],'abd+ps':['ab_0.0','ab_0.03','ad_0.0','ad_0.03','ps_cum'],'abd+gg':['ab_0.0','ab_0.03','ad_0.0','ad_0.03','gg_o','gg_c'],
        'bg0':['bg_0.0'],'bg3':['bg_0.03'],'bg6':['bg_0.06'],'bgall':['bg_0.0','bg_0.03','bg_0.06','bg_dark'],'bgo':['bgo_40','bgo_50','bgo_60'],
        'gg':['gg_o','gg_c'],'ps':['ps_cum'],'bg+gg':['bg_0.03','bg_dark','gg_o','gg_c'],'all':CURVES,'bg3+ps':['bg_0.03','ps_cum'],'gg+ps':['gg_o','gg_c','ps_cum']}
    res=[]
    for cn,cs in CS.items():
        for a in [1,10,100]:
            for ud in [True,False]:
                e,_=loo(cs,a,'median',0,ud); res.append((cn,a,ud,'median',e.mean()))
    R=pd.DataFrame(res,columns=['curves','alpha','use_d','fine','emd']).sort_values('emd'); print(R.head(15).to_string(index=False))
    best=R.iloc[0]
    for fm,fk in [('median',0),('knn',3),('knn',5),('knn',8),('ridge',10),('ridge',100)]:
        e,P=loo(CS[best.curves],best.alpha,fm,fk,best.use_d); print(fm,fk,round(e.mean(),2))
