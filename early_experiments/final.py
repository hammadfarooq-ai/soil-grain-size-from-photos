exec(open('mr.py').read().split("if __name__")[0])
M1,R1=pickle.load(open('out_feats/feats.pkl','rb')); d1=pd.DataFrame(R1)
def agg1(k,ids,test): d=d1[d1.test==test]; return np.stack([np.stack(d[d.sid==s][k].values).mean(0) for s in ids])
HP=agg1('hand_ps',sids,False); HPt=agg1('hand_ps',tids,True)
RAT=Y[:,:6]/np.maximum(Y[:,[6]],1)
def fine_ratio(Xtr,Rtr,Xte,c=3):
    sc=StandardScaler().fit(Xtr); return np.clip(PLSRegression(c,scale=False).fit(sc.transform(Xtr),Rtr).predict(sc.transform(Xte)),0,1.05)
def pipeline(Atr,Ytr,HPtr,Ate,HPte,tps_te,alpha=10,w02=0.5):
    mdl=fit(Atr,Ytr,[4.5,1.5],CURVES,alpha); c=predict(mdl,Ate,tps_te,CURVES); k=len(HPte)
    P=np.zeros((k,11)); P[:,10]=100
    for d in [2,6.3,20,63]: P[:,CI[d]]=c[d]
    r=fine_ratio(HPtr,Ytr[:,:6]/np.maximum(Ytr[:,[6]],1),HPte); P[:,:6]=r*P[:,[6]]
    if 0.63 in c: P[:,5]=0.5*P[:,5]+0.5*c[0.63]
    if 0.2 in c:
        new02=(1-w02)*P[:,4]+w02*c[0.2]; s=new02/np.maximum(P[:,4],1e-3); P[:,:4]*=np.clip(s,0.3,3)[:,None]; P[:,4]=new02
    return mono(P),c
if __name__=='__main__':
    for alpha in [1,10,30]:
        Pl=np.zeros_like(Y)
        for i in range(n):
            m=np.arange(n)!=i; Pl[i]=pipeline(sub(A,m),Y[m],HP[m],sub(A,[i]),HP[[i]],[4.5],alpha)[0][0]
        print('alpha',alpha,'LOO EMD',emd(Y,Pl).mean().round(2))
    P,c=pipeline(A,Y,HP,AT,HPt,[4.5,13.5],10)
    P0,_=pipeline(A,Y,HP,AT,HPt,[4.5],10)
    print('highres F(0.2),F(0.63):',{t[4:20]:(round(c[0.2][j],1),round(c[0.63][j],1)) for j,t in enumerate(tids)})
    out=pd.DataFrame(P.round(2),columns=COLS); out.insert(0,'sample_id',tids); out.to_csv('submission_v4_mr.csv',index=False); print(out.round(1).to_string())
    o0=pd.DataFrame(P0.round(2),columns=COLS); o0.insert(0,'sample_id',tids); o0.to_csv('submission_v4_mr_lowres.csv',index=False)
