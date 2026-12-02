exec(open('samfeat.py').read())
from sklearn.cross_decomposition import PLSRegression
P2,P6=pickle.load(open('loo_p2p6.pkl','rb')); Pc=mono(0.5*P2+0.5*P6)
M1,R1=pickle.load(open('out_feats/feats.pkl','rb')); d1=pd.DataFrame(R1)
def agg1(k,ids,test): d=d1[d1.test==test]; return np.stack([np.stack(d[d.sid==s][k].values).mean(0) for s in ids])
def sam_scal(ids,test):
    d=SD[SD.test==test]; return np.stack([[d[d.sid==s].cover.mean(), np.log1p(d[d.sid==s].ngr.mean())]+list(np.stack(d[d.sid==s]['sm_eqd'].values).mean(0)[[4,6,8,10]]) for s in ids])
FE={'color':A['color'],'sc1':scale_feats(A,1,['gg_o','gg_c','ps_cum']),'hps':agg1('hand_ps',sids,False),'hcol':agg1('hand_col',sids,False),
    'sam':sam_scal(sids,False),'grad':np.column_stack([A[c] for c in SCAL]),'dino1':agg1('dino_s1',sids,False)}
R=Y[:,:6]/np.maximum(Y[:,[6]],1)
def ev(Xf,model,target='ratio'):
    Pr=np.zeros((n,6))
    for i in range(n):
        m=np.arange(n)!=i; sc=StandardScaler().fit(Xf[m]); a=sc.transform(Xf[m]); b=sc.transform(Xf[[i]])
        T=R[m] if target=='ratio' else logit(np.clip(R[m]*100,0.5,99.5))
        if model[0]=='ridge': p=Ridge(alpha=model[1]).fit(a,T).predict(b)[0]
        elif model[0]=='pls': p=PLSRegression(model[1],scale=False).fit(a,T).predict(b)[0]
        elif model[0]=='knn':
            dd=((b-a)**2).sum(1)**.5; idx=np.argsort(dd)[:model[1]]; w=1/(dd[idx]+1e-6); p=(T[idx]*w[:,None]).sum(0)/w.sum()
        Pr[i]=p if target=='ratio' else sig(p)/100
    P=Pc.copy(); P[:,:6]=np.clip(Pr,0,1.05)*P[:,[6]]; return emd(Y,mono(P)).mean(), Pr
combos={'color+sc1':['color','sc1'],'hps':['hps'],'sam':['sam'],'sam+color':['sam','color'],'sam+hps':['sam','hps'],'sam+color+sc1':['sam','color','sc1'],
        'hps+color+sc1':['hps','color','sc1'],'grad':['grad'],'sam+grad':['sam','grad'],'all':['sam','color','sc1','hps','grad']}
res=[]
for cn,ks in combos.items():
    Xf=np.column_stack([FE[k] for k in ks])
    for mdl in [('ridge',3),('ridge',10),('ridge',30),('ridge',100),('pls',1),('pls',2),('pls',3),('knn',3),('knn',5)]:
        for tg in ['ratio','logit']:
            res.append((cn,str(mdl),tg,ev(Xf,mdl,tg)[0]))
Rr=pd.DataFrame(res,columns=['feats','model','target','emd']).sort_values('emd'); print(Rr.head(15).to_string(index=False))
print(Rr.groupby('feats').emd.min().sort_values().to_string())
