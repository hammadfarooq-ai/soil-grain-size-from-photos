exec(open('v8.py').read().split("# test")[0])     # gives Pc (v7-type coarse LOO), FE/FT, fine ensemble funcs (Prs = v8 fine LOO ratios)
exec(open('eqcv.py').read().split("dsets=")[0].split("tr=pd.read_csv")[0])
import pickle as _p
FTRq,FTEq,DG=_p.load(open('eqdino_agg.pkl','rb'))
def Fd(y,d): return np.interp(np.log10(d),np.log10(X),y)
DS=[d for d in DG if d<=32]
def eq_model(idx,alpha=1000):
    Xs=np.vstack([FTRq[d][idx] for d in DS]); ys=np.concatenate([logit(np.array([Fd(Y[i],d) for i in idx])) for d in DS])
    sc=StandardScaler().fit(Xs); m=Ridge(alpha=alpha).fit(sc.transform(Xs),ys); return lambda F,j: np.array([sig(m.predict(sc.transform(F[d][j])))  for d in DS]).T
def at_supports(Pdg):   # Pdg: rows x len(DS) cumulative at DS -> values at 2,6.3,20
    return np.array([[np.interp(np.log(s),np.log(DS),row) for s in [2,6.3,20]] for row in Pdg])
Peq=np.zeros((n,3))
for i in range(n):
    idx=np.where(np.arange(n)!=i)[0]; f=eq_model(idx); Peq[i]=at_supports(f(FTRq,[i]))[0]
print('eqDINO support MAE 2/6.3/20:',np.abs(Peq-Y[:,6:9]).mean(0).round(2),' v7-type:',np.abs(Pc[:,6:9]-Y[:,6:9]).mean(0).round(2))
rv8=np.mean(Prs,0); rv7=ev(np.column_stack([FE['color'],FE['sc1']]),('ridge',10),'ratio')[1]
def assemble(C,r,P63):
    P=np.zeros((len(C),11)); P[:,10]=100; P[:,6:9]=C; P[:,9]=P63; P[:,:6]=np.clip(r,0,1.05)*P[:,[6]]; return mono(P)
for wc in [0.5,1.0]:
    for nm,r in [('fine_v7',rv7),('fine_mix',0.5*rv7+0.5*rv8),('fine_v8',rv8)]:
        C=wc*Peq+(1-wc)*Pc[:,6:9]; print(f'w_eq={wc} {nm}: LOO EMD',emd(Y,assemble(C,r,Pc[:,9])).mean().round(2))
# ---- test ----
f=eq_model(np.arange(n)); Ceq=at_supports(f(FTEq,np.arange(len(tids))))
pickle.dump(Ceq,open('eq_test_coarse.pkl','wb'))
print(pd.DataFrame(Ceq.round(0),columns=['2','6.3','20'],index=[t[4:24] for t in tids]).to_string())
