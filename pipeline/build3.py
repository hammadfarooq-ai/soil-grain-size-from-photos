import sys; sys.path.insert(0,'v2')
from build2 import *
def sand_k(s,k):
    P,(a,b)=sand_curve(s); z0=a+b*np.log2(0.71)
    return np.array([100*N.cdf(z0+k*b*(np.log2(d)-np.log2(0.71))) if d<0.71 else P[i] for i,d in enumerate(X)])
def build3(wg,k,name):
    build(1.0,wg,name); B=pd.read_csv(name).set_index('sample_id')[COLS]
    for s in SAND: B.loc[s]=sand_k(s,k)
    o=pd.DataFrame(mono(B.loc[TIDS].values).round(2),columns=COLS); o.insert(0,'sample_id',TIDS); o.to_csv(name,index=False); return o
if __name__=='__main__':
    build3(float(sys.argv[1]),float(sys.argv[2]),sys.argv[3])
