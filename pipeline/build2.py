import sys; sys.path.insert(0,'v2')
from build1 import *
old=pd.read_csv('submission_v13a.csv').set_index('sample_id')[COLS]
def sand_c(s,c):
    P,(a,b)=sand_curve(s); return np.array([100*N.cdf(a+b*np.log2(d/c)) if d/c<2 else 100*(1-C(s,d/c)) for d in X])
def build(c=1.0,wg=0.5,name=None):
    P={s:old.loc[s].values.copy() for s in TIDS}
    for s in SAND: P[s]=sand_c(s,c)
    for s in ['HPC_Muenster_BS6_9_0-10m','HPC_Testfeld Lidl WHV']: P[s]=(1-wg)*old.loc[s].values+wg*gravel_curve(s)
    M=mono(np.array([P[s] for s in TIDS])); o=pd.DataFrame(M.round(2),columns=COLS); o.insert(0,'sample_id',TIDS)
    if name: o.to_csv(name,index=False)
    return M
if __name__=='__main__':
    c=float(sys.argv[1]); wg=float(sys.argv[2]); M=build(c,wg,sys.argv[3]); print(pd.DataFrame(M.round(0).astype(int),index=[t[4:22] for t in TIDS],columns=COLS).to_string())
