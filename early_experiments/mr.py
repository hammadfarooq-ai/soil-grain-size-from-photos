import pickle, numpy as np, pandas as pd, warnings, os; warnings.filterwarnings('ignore')
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import PLSRegression
F4=pickle.load(open('out_feats4/feats4.pkl','rb')); SC=F4['SC']; df=pd.DataFrame(F4['ROWS'])
tr=pd.read_csv('data/Training_labels_updated.csv'); COLS=[c for c in tr.columns if c!='sample_id']
X=np.array([0.002,0.0063,0.02,0.063,0.2,0.63,2,6.3,20,63,200]); DL=np.diff(np.log10(X)); CI={x:i for i,x in enumerate(X)}
def emd(y,p): e=np.abs(y-p); return ((e[:,1:]+e[:,:-1])/2*DL).sum(1)
def mono(p): p=np.clip(p,0,100); p=np.maximum.accumulate(p,axis=1); p[:,-1]=100; return p
sids=tr.sample_id.values; Y=tr[COLS].values.astype(float); n=len(sids)
tids=pd.read_csv('data/sample_submission.csv').sample_id.values
CURVES=[c for c in df.columns if c.startswith(('bg_','bgo_','gg_','ps_cum','ab_','ad_'))]
def agg(ids,test,tp):
    d=df[(df.test==test)&(df.tp==tp)]; return {c:np.stack([np.stack(d[d.sid==s][c].values).mean(0) for s in ids]) for c in CURVES}
A={tp:agg(sids,False,tp) for tp in [4.5,1.5]}; AT={tp:agg(tids,True,tp) for tp in [4.5,13.5,1.5]}
lsc=np.log(SC); MULT=[1/8,1/4,1/2,1,2]; MINPX=2.5
def at_scale(curve,d): return np.array([np.interp(np.log(d),lsc,row) for row in curve])
def feats(Aa,d,tp,curves): 
    f=np.column_stack([at_scale(Aa[c],d*m) for c in curves for m in MULT]); return np.column_stack([f,np.full(len(f),np.log(d*tp))])
def logit(p): p=np.clip(p/100,0.01,0.99); return np.log(p/(1-p))
def sig(z): return 100/(1+np.exp(-z))
DS=[0.2,0.63,2,6.3,20,63]
def valid(d,tp): return d*tp>=MINPX
def fit(Atr,Ytr,tps,curves,alpha):
    Xs=[];ys=[]
    for tp in tps:
        for d in DS:
            if valid(d,tp): Xs.append(feats(Atr[tp],d,tp,curves)); ys.append(logit(Ytr[:,CI[d]]))
    Xs=np.vstack(Xs); ys=np.concatenate(ys); sc=StandardScaler().fit(Xs); return sc,Ridge(alpha=alpha).fit(sc.transform(Xs),ys)
def predict(model,Ate,tps,curves):
    sc,m=model; out={}
    for d in DS:
        ps=[sig(m.predict(sc.transform(feats(Ate[tp],d,tp,curves)))) for tp in tps if valid(d,tp)]
        if ps: out[d]=np.mean(ps,0)
    return out
def sub(Aa,idx): return {tp:{k:v[idx] for k,v in D.items()} for tp,D in Aa.items()}
if __name__=='__main__':
    for tps_tr in [[4.5],[4.5,1.5]]:
        for alpha in [1,10]:
            Pc={tp:np.zeros((n,11))*np.nan for tp in [4.5,1.5]}
            for i in range(n):
                m=np.arange(n)!=i; mdl=fit(sub(A,m),Y[m],tps_tr,CURVES,alpha)
                for tp in [4.5,1.5]:
                    o=predict(mdl,sub(A,[i]),[tp],CURVES)
                    for d,v in o.items(): Pc[tp][i,CI[d]]=v[0]
            for tp in [4.5,1.5]:
                cols=[CI[d] for d in [2,6.3,20,63]]; err=np.nanmean(np.abs(Pc[tp][:,cols]-Y[:,cols]),0)
                print('train',tps_tr,'a',alpha,'eval@',tp,'MAE at 2/6.3/20/63:',err.round(1), '| 0.63:',np.nanmean(np.abs(Pc[tp][:,5]-Y[:,5])).round(1) if tp==4.5 else '')
