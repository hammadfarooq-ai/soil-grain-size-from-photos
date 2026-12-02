exec(open('samfeat.py').read())
exec(open('eqcv.py').read().split("dsets=")[0].split("E=pd.DataFrame")[0])
EV2=[2.0,5.657,22.627]; Tt=np.array([[Fd(Y[i],d) for d in EV2] for i in range(n)])
def zz(v): v=np.clip(v,0.01,0.99); return np.log((1-v)/v)
DTR=[1.41,2,2.83,4,5.657,8,11.31,16,22.63,32]
def fitc(idx):
    x=np.concatenate([zz(at_scale(sub(A,idx)['sm_eqd'],d*0.71)) for d in DTR]); y=np.concatenate([logit(np.array([Fd(Y[i],d) for i in idx])) for d in DTR]); b,a=np.polyfit(x,y,1); return a,b
Ps=np.zeros((n,3))
for i in range(n):
    idx=np.where(np.arange(n)!=i)[0]; a,b=fitc(idx); Ps[i]=[sig(a+b*zz(at_scale(sub(A,[i])['sm_eqd'],d*0.71)))[0] for d in EV2]
print('SAM single-feature (dense-trained) fair MAE',np.abs(Ps-Tt).mean().round(2))
Pe=pickle.load(open('eq_loo_sparse.pkl','rb'))
for w in [0.25,0.5,0.75]: print('blend w_eq',w,np.abs((1-w)*Ps+w*Pe-Tt).mean().round(2))
