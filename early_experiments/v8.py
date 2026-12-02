exec(open('fine3.py').read().split("for k in")[0])
CFG=[('hps',('pls',3),'ratio'),('grad',('knn',3),'logit'),('sam+grad',('knn',3),'ratio')]
cmb={'hps':['hps'],'grad':['grad'],'sam+grad':['sam','grad']}
Prs=[ev(np.column_stack([FE[k] for k in cmb[c]]),m,t)[1] for c,m,t in CFG]
P=Pc.copy(); P[:,:6]=np.clip(np.mean(Prs,0),0,1.05)*P[:,[6]]; print('ENSEMBLE fine LOO',emd(Y,mono(P)).mean().round(2))
# test
def fitpred(Xtr,Xte,model,target):
    sc=StandardScaler().fit(Xtr); a=sc.transform(Xtr); b=sc.transform(Xte); T=R if target=='ratio' else logit(np.clip(R*100,0.5,99.5))
    if model[0]=='pls': p=PLSRegression(model[1],scale=False).fit(a,T).predict(b)
    else:
        dd=((b[:,None]-a[None])**2).sum(-1)**.5; idx=np.argsort(dd,1)[:,:model[1]]; w=1/(np.take_along_axis(dd,idx,1)+1e-6); p=(T[idx]*w[...,None]).sum(1)/w.sum(1,keepdims=True)
    return p if target=='ratio' else sig(p)/100
rt=np.mean([fitpred(np.column_stack([FE[k] for k in cmb[c]]),np.column_stack([FT[k] for k in cmb[c]]),m,t) for c,m,t in CFG],0)
v7=pd.read_csv('submission_v7_blend26.csv'); PT=v7.iloc[:,1:].values.copy(); PT[:,:6]=np.clip(rt,0,1.05)*PT[:,[6]]; PT=mono(PT)
out=pd.DataFrame(PT.round(2),columns=COLS); out.insert(0,'sample_id',tids); out.to_csv('submission_v8.csv',index=False); print(out.round(1).to_string())
e=np.abs(PT-v7.iloc[:,1:].values); print('EMD(v8,v7):',((e[:,1:]+e[:,:-1])/2*DL).sum(1).round(1))
