import sys; sys.path.insert(0,'v2')
from samlib import *
from scipy.stats import norm as N
FINE=[s for s in SIDS if YD[s][3]>=30]+['H616']; GRV=[s for s in SIDS if s not in FINE]
SAND=[s for s in TIDS if 'Airbus' in s or 'Kleinkummerfeld' in s]
def C(s,d): return min(1.0,coarser(s,d,key='gb',size='eq',hi=520))
def sand_curve(s,pts=(0.71,1.0,1.41,2.0)):
    z=np.array([N.ppf(np.clip(1-C(s,d),0.02,0.98)) for d in pts]); b,a=np.polyfit(np.log2(pts),z,1); b=float(np.clip(b,0.6,1.5)); a=np.mean(z[:2]-b*np.log2(pts[:2]))
    P=np.array([100*N.cdf(a+b*np.log2(d)) if d<2 else 100*(1-C(s,d)) for d in X]); return P,(a,b)
def clod_curve(): return np.mean([YD[s] for s in FINE if s!='H616'],0)
GT=np.mean([YD[s][:6]/YD[s][5] for s in GRV],0)   # gravel tail ratios F(d)/F(0.63)
def gravel_curve(s):
    tot=max(1.0,coarser(s,0.4,key='gb',size='eq',hi=520)); P=np.array([100*(1-coarser(s,d,key='gb',size='eq',hi=520)/tot) for d in X]); P[:6]=GT*P[5]; return P
if __name__=='__main__':
    old=pd.read_csv('submission_v13a.csv').set_index('sample_id')[COLS]
    def save(P,name):
        P=mono(np.array([P[s] for s in TIDS])); o=pd.DataFrame(P.round(2),columns=COLS); o.insert(0,'sample_id',TIDS); o.to_csv(name,index=False)
        print(name); print(pd.DataFrame(P.round(0).astype(int),index=[t[4:22] for t in TIDS],columns=COLS).to_string())
    P1={s:old.loc[s].values.copy() for s in TIDS}
    for s in SAND: P1[s],ab=sand_curve(s); print(s,'probit a,b',np.round(ab,2))
    save(P1,'submission_v20.csv')
    P2=dict(P1); P2['HPC_Audorfring']=clod_curve(); save(P2,'submission_v21.csv')
    P3=dict(P1)
    for s in ['HPC_Muenster_BS6_9_0-10m','HPC_Testfeld Lidl WHV']: P3[s]=0.5*old.loc[s].values+0.5*gravel_curve(s); print(s,gravel_curve(s).round(0))
    save(P3,'submission_v22.csv')
