exec(open('eq.py').read().split("for tps in")[0])
BIN=[c for c in CURVES if c.startswith(('bg_','bgo_','ab_','ad_'))]
MM=[0.5,0.71,1,1.41,2]
def z_of(Aa,c,d,m):
    v=at_scale(Aa[c],d*m); return np.log(np.clip(1-v,0.01,0.99)/np.clip(v,0.01,0.99))
def fit_cal(Atr,Ytr,c,m,tps=[4.5],ds=[2,6.3,20,63]):
    x=np.concatenate([z_of(Atr[tp],c,d,m) for tp in tps for d in ds if d*tp>=MINPX]); y=np.concatenate([logit(Ytr[:,CI[d]]) for tp in tps for d in ds if d*tp>=MINPX])
    b,a=np.polyfit(x,y,1); return a,b
res=[]
for c in BIN:
    for m in MM:
        for tps in [[4.5],[4.5,1.5]]:
            Pl=np.zeros((n,4))
            for i in range(n):
                msk=np.arange(n)!=i; a,b=fit_cal(sub(A,msk),Y[msk],c,m,tps)
                Pl[i]=[sig(a+b*z_of(sub(A,[i])[4.5],c,d,m))[0] for d in [2,6.3,20,63]]
            a,b=fit_cal(A,Y,c,m,tps); T=np.array([sig(a+b*z_of(AT[4.5],c,d,m)) for d in [2,6.3,20,63]]).T
            res.append((c,m,len(tps),np.abs(Pl-Y[:,6:10]).mean().round(2),round(b,2),T[[1,2,9]].round(0).tolist()))
R=pd.DataFrame(res,columns=['curve','m','ntp','MAE_coarse','slope','test Aud/Mue/Test F(2,6.3,20,63)']).sort_values('MAE_coarse')
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',120); print(R.head(25).to_string(index=False))
