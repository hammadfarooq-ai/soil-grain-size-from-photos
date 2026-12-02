exec(open('samfeat.py').read())
MM=[0.5,0.71,1,1.41,2]
def z_of(Aa,c,d,m):
    v=at_scale(Aa[c],d*m); return np.log(np.clip(1-v,0.01,0.99)/np.clip(v,0.01,0.99))
def fit_cal(Atr,Ytr,c,m,ds):
    x=np.concatenate([z_of(Atr,c,d,m) for d in ds]); y=np.concatenate([logit(Ytr[:,CI[d]]) for d in ds]); b,a=np.polyfit(x,y,1); return a,b
res=[]
for ds in [[2,6.3,20,63],[0.63,2,6.3,20,63]]:
  for c in SCUR:
    for m in MM:
        Pl=np.zeros((n,4))
        for i in range(n):
            msk=np.arange(n)!=i; a,b=fit_cal(sub(A,msk),Y[msk],c,m,ds); Pl[i]=[sig(a+b*z_of(sub(A,[i]),c,d,m))[0] for d in [2,6.3,20,63]]
        a,b=fit_cal(A,Y,c,m,ds); T=np.array([sig(a+b*z_of(AT,c,d,m)) for d in [2,6.3,20,63]]).T
        res.append((len(ds),c,m,np.abs(Pl-Y[:,6:10]).mean().round(2),round(b,2),T[[1,2,9]].round(0).astype(int).tolist()))
R=pd.DataFrame(res,columns=['nds','curve','m','MAE_coarse','slope','test Aud/Mue/Test F(2,6.3,20,63)']).sort_values('MAE_coarse')
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',120); print(R.head(20).to_string(index=False))
print('ref: best bg single-feature MAE 8.47; pooled all-curves model coarse MAE:')
e,P=loo(CURVES,1,'ridge',10,False); print(np.abs(P[:,6:10]-Y[:,6:10]).mean().round(2))
for cs_name,cs in [('all+sam',CURVES+SCUR),('sam',SCUR),('ps+sam',['ps_cum']+SCUR),('ef+ps+sam',['ef1','ef2','ps_cum']+SCUR)]:
    for a in [1,3]:
        e,P=loo(cs,a,'ridge',10,False); T=full_pred(A,Y,AT,cs,a,'ridge',10,False)[0]
        print(cs_name,a,'LOO',e.mean().round(2),'coarseMAE',np.abs(P[:,6:10]-Y[:,6:10]).mean().round(2),'| Aud/Mue/Test F(2,6.3,20):',T[[1,2,9]][:,6:9].round(0).tolist())
