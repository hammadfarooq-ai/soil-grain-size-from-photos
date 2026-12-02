import pickle, numpy as np, pandas as pd
tr=pd.read_csv('data/Training_labels_updated.csv'); COLS=[c for c in tr.columns if c!='sample_id']; sids=tr.sample_id.values; Y=tr[COLS].values.astype(float); n=len(sids)
tids=pd.read_csv('data/sample_submission.csv').sample_id.values
X=np.array([0.002,0.0063,0.02,0.063,0.2,0.63,2,6.3,20,63,200]); CI={x:i for i,x in enumerate(X)}
S1=pd.DataFrame(pickle.load(open('out_sam/sam_grains.pkl','rb'))); S1['tp']=4.5
S2=pd.DataFrame(pickle.load(open('out_sam2/sam2.pkl','rb')))
S=pd.concat([S1,S2],ignore_index=True)
def G(r,d):   # area fraction of grains with eq. diameter >= d (mm), border-elongated artifacts removed
    g=r.grains
    if len(g)==0: return 0.0
    keep=~((g[:,5]>0)&(g[:,2]/np.maximum(g[:,1],1e-3)>4)); g=g[keep]
    eqd=np.sqrt(4*g[:,0]/np.pi)/r.tp; return g[:,0][eqd>=d].sum()/(r.H*r.W)
def z(v): v=np.clip(v,0.01,0.99); return np.log((1-v)/v)
def logit(p): p=np.clip(p/100,0.01,0.99); return np.log(p/(1-p))
def sig(x): return 100/(1+np.exp(-x))
M=0.71; MINPX=6
def feat(ids,test,tp,d):
    d_=S[(S.test==test)&(S.tp==tp)]; return np.array([np.mean([G(r,d*M) for r in d_[d_.sid==s].itertuples()]) for s in ids])
DS=[0.63,2,6.3,20,63]
TR={(tp,d):feat(sids,False,tp,d) for tp in [4.5,1.5] for d in DS}
TE={(tp,d):feat(tids,True,tp,d) for tp in [4.5,13.5] for d in DS}
def fit(idx,tps):
    x=[];y=[]
    for tp in tps:
        for d in DS:
            if d*tp>=MINPX: x.append(z(TR[(tp,d)][idx])); y.append(logit(Y[idx,CI[d]]))
    b,a=np.polyfit(np.concatenate(x),np.concatenate(y),1); return a,b
for tps in [[4.5],[4.5,1.5]]:
    for ev_tp in [4.5,1.5]:
        err=[]
        for i in range(n):
            m=np.arange(n)!=i; a,b=fit(m,tps)
            for d in DS:
                if d*ev_tp>=MINPX: err.append(abs(sig(a+b*z(TR[(ev_tp,d)][i]))-Y[i,CI[d]]))
        print('train',tps,'eval@',ev_tp,'MAE',round(np.mean(err),2))
a,b=fit(np.arange(n),[4.5,1.5]); print('calib a,b',round(a,2),round(b,2))
for tp in [4.5,13.5]:
    print('test tp',tp); print(pd.DataFrame({str(d):sig(a+b*z(TE[(tp,d)])).round(0) for d in DS if d*tp>=MINPX},index=[t[4:24] for t in tids]).to_string())
pickle.dump((a,b,TE),open('sam2_cal.pkl','wb'))
