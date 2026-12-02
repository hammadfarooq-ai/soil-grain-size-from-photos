import pickle,numpy as np,pandas as pd
a,b,TE=pickle.load(open('sam2_cal.pkl','rb'))
def z(v): v=np.clip(v,0.01,0.99); return np.log((1-v)/v)
hi=100/(1+np.exp(-(a+b*z(TE[(13.5,0.63)]))))
for base,out in [('submission_v7_blend26.csv','submission_v9a.csv'),('submission_v8.csv','submission_v9b.csv')]:
    d=pd.read_csv(base); P=d.iloc[:,1:].values.copy(); old=P[:,5].copy()
    new=np.minimum(0.5*old+0.5*hi,P[:,6]); f=new/np.maximum(old,1e-6); P[:,:5]*=f[:,None]; P[:,5]=new
    P=np.maximum.accumulate(np.clip(P,0,100),1); P[:,-1]=100
    o=pd.DataFrame(P.round(2),columns=d.columns[1:]); o.insert(0,'sample_id',d.sample_id); o.to_csv(out,index=False)
    print(out,'F(0.63) old->new:',list(zip(old.round(0),new.round(0))))
