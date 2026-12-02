exec(open('cv2s.py').read().split("if __name__")[0])
import pickle
from sklearn.cross_decomposition import PLSRegression
e,Pc=loo(CURVES,1,'median',0,False)   # coarse part LOO (fine part replaced below)
M1,R1=pickle.load(open('out_feats/feats.pkl','rb')); d1=pd.DataFrame(R1)
def agg1(k,ids,test): d=d1[d1.test==test]; return np.stack([np.stack(d[d.sid==s][k].values).mean(0) for s in ids])
FE={'color':A['color'],'sc1':scale_feats(A,1,['gg_o','gg_c','ps_cum']),'sc2':scale_feats(A,2,['ab_0.0','ad_0.0','bg_0.03']),
    'grad':np.column_stack([A[c] for c in SCAL]),'hps':agg1('hand_ps',sids,False),'hgr':agg1('hand_gr',sids,False),'hcol':agg1('hand_col',sids,False),
    'dino1':agg1('dino_s1',sids,False),'dino2':agg1('dino_s2',sids,False),'cnx1':agg1('cnx_s1',sids,False),'cnx2':agg1('cnx_s2',sids,False)}
R=Y[:,:6]/np.maximum(Y[:,[6]],1)
def ev(Xf,model):
    Pr=np.zeros_like(R)
    for i in range(n):
        m=np.arange(n)!=i; sc=StandardScaler().fit(Xf[m]); a=sc.transform(Xf[m]); b=sc.transform(Xf[[i]])
        if model[0]=='ridge': Pr[i]=Ridge(alpha=model[1]).fit(a,R[m]).predict(b)[0]
        elif model[0]=='pls': Pr[i]=PLSRegression(model[1],scale=False).fit(a,R[m]).predict(b)[0]
        elif model[0]=='knn':
            dd=((b-a)**2).sum(1)**.5; idx=np.argsort(dd)[:model[1]]; w=1/(dd[idx]+1e-6); Pr[i]=(R[m][idx]*w[:,None]).sum(0)/w.sum()
    P=Pc.copy(); P[:,:6]=np.clip(Pr,0,1.05)*P[:,[6]]; return emd(Y,mono(P)).mean()
combos={k:[k] for k in FE}; combos.update({'color+sc1':['color','sc1'],'color+sc1+grad':['color','sc1','grad'],'hcol+hps':['hcol','hps'],'hand':['hcol','hps','hgr'],
   'hand+sc':['hcol','hps','hgr','sc1','sc2','grad'],'color+dino1':['color','dino1'],'dino12':['dino1','dino2'],'cnx12':['cnx1','cnx2'],'hand+dino1':['hcol','hps','hgr','dino1']})
res=[]
for cn,ks in combos.items():
    Xf=np.column_stack([FE[k] for k in ks])
    for mdl in [('ridge',1),('ridge',10),('ridge',100),('ridge',1000),('pls',1),('pls',2),('pls',3),('knn',3),('knn',5)]:
        res.append((cn,str(mdl),ev(Xf,mdl)))
Rr=pd.DataFrame(res,columns=['feats','model','emd']).sort_values('emd'); print(Rr.head(20).to_string(index=False)); print(Rr.groupby('feats').emd.min().sort_values().to_string())
