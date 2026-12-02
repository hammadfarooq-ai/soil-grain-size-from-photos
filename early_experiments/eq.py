exec(open('mr.py').read().split("if __name__")[0])
exec(open('final.py').read().split("def pipeline")[0].split("exec(open('mr.py')")[1].split("\n",1)[1])
DS2=[0.63,2,6.3,20,63]
def feats_eq(Aa,d,curves): return np.column_stack([at_scale(Aa[c],d*m) for c in curves for m in MULT])
def fit_eq(Atr,Ytr,tps,curves,alpha,ds=DS2):
    Xs=[];ys=[]
    for tp in tps:
        for d in ds:
            if d*tp>=MINPX: Xs.append(feats_eq(Atr[tp],d,curves)); ys.append(logit(Ytr[:,CI[d]]))
    Xs=np.vstack(Xs); ys=np.concatenate(ys); sc=StandardScaler().fit(Xs); return sc,Ridge(alpha=alpha).fit(sc.transform(Xs),ys)
def pred_eq(mdl,Ate,tp,curves,ds=DS2):
    sc,m=mdl; return {d:sig(m.predict(sc.transform(feats_eq(Ate[tp],d,curves)))) for d in ds}
from sklearn.linear_model import Ridge as _R
def fine_r(Atr,Ytr,Ate,alpha=10):
    Xtr=np.column_stack([Atr['color'],Atr['sc1']]); Xte=np.column_stack([Ate['color'],Ate['sc1']])
    sc=StandardScaler().fit(Xtr); R=Ytr[:,:6]/np.maximum(Ytr[:,[6]],1); return np.clip(_R(alpha=alpha).fit(sc.transform(Xtr),R).predict(sc.transform(Xte)),0,1.2)
# fine features from feats3 (color, sc1) as in v2
F3=pickle.load(open('out_feats3/feats3.pkl','rb')); d3=pd.DataFrame(F3['ROWS'])
def a3(c,ids,test): d=d3[d3.test==test]; return np.stack([np.stack(d[d.sid==s][c].values).mean(0) for s in ids])
def sc1(ids,test): return np.column_stack([np.array([np.interp(np.log(1*m),lsc,r) for r in a3(c,ids,test)]) for c in ['gg_o','gg_c','ps_cum'] for m in MULT])
FTR={'color':a3('color',sids,False),'sc1':sc1(sids,False)}; FTE={'color':a3('color',tids,True),'sc1':sc1(tids,True)}
def full(Atr,Ytr,Ftr,Ate,Fte,tps,alpha,tp_te=4.5):
    mdl=fit_eq(Atr,Ytr,tps,CURVES,alpha); c=pred_eq(mdl,Ate,tp_te,CURVES); k=len(Fte['color'])
    P=np.zeros((k,11)); P[:,10]=100
    for d in [2,6.3,20,63]: P[:,CI[d]]=c[d]
    P[:,:6]=fine_r(Ftr,Ytr,Fte)*P[:,[6]]; return mono(P)
subF=lambda F,idx:{k:v[idx] for k,v in F.items()}
for tps in [[4.5],[4.5,1.5]]:
    for alpha in [0.3,1,3]:
        Pl=np.zeros_like(Y)
        for i in range(n):
            m=np.arange(n)!=i; Pl[i]=full(sub(A,m),Y[m],subF(FTR,m),sub(A,[i]),subF(FTR,[i]),tps,alpha)[0]
        P=full(A,Y,FTR,AT,FTE,tps,alpha)
        print(tps,alpha,'LOO',emd(Y,Pl).mean().round(2),'| test F(2,6.3,20,63) Aud/Mue/Test:',[list(P[j,6:10].round(0)) for j in [1,2,9]])
