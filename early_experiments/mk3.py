import pandas as pd,numpy as np,pickle,sys
w_eq=float(sys.argv[1]); fine=sys.argv[2]; out=sys.argv[3]; hires=int(sys.argv[4]) if len(sys.argv)>4 else 1
v7=pd.read_csv('submission_v7_blend26.csv'); v8=pd.read_csv('submission_v8.csv'); Ceq=pickle.load(open('eq_test_coarse_b32a3000.pkl','rb'))
P=v7.iloc[:,1:].values.copy(); P[:,6:9]=(1-w_eq)*P[:,6:9]+w_eq*Ceq
r7=v7.iloc[:,1:7].values/np.maximum(v7.iloc[:,[7]].values,1e-6); r8=v8.iloc[:,1:7].values/np.maximum(v8.iloc[:,[7]].values,1e-6)
r={'v7':r7,'v8':r8,'mix':0.5*r7+0.5*r8}[fine]; P[:,:6]=np.clip(r,0,1.05)*P[:,[6]]
if hires:
    a,b,TE=pickle.load(open('sam2_cal.pkl','rb')); z=lambda v:np.log((1-np.clip(v,.01,.99))/np.clip(v,.01,.99))
    hi=100/(1+np.exp(-(a+b*z(TE[(13.5,0.63)])))); old=P[:,5].copy(); new=np.minimum(0.5*old+0.5*hi,P[:,6]); P[:,:5]*=(new/np.maximum(old,1e-6))[:,None]; P[:,5]=new
P=np.maximum.accumulate(np.clip(P,0,100),1); P[:,-1]=100
o=pd.DataFrame(P.round(2),columns=v7.columns[1:]); o.insert(0,'sample_id',v7.sample_id); o.to_csv(out,index=False); print(o.round(0).iloc[[1,2,9]].to_string())
