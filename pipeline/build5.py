import sys; sys.path.insert(0,'v2')
from build1 import *
def Cq(s,d): return min(1.0,coarser(s,d,key='gq',size='eq',hi=520))
def gravel_q(base, name):
    """sand rows: values at d>=2 mm from quality-first SAM masks (big-first greedy picks sand clusters/clods as gravel)"""
    B=pd.read_csv(base).set_index('sample_id')[COLS].copy()
    for s in SAND:
        for c,d in zip(COLS,X):
            if 2<=d<200: B.loc[s,c]=100*(1-Cq(s,d))
    M=mono(B.loc[TIDS].values); o=pd.DataFrame(M.round(2),columns=COLS); o.insert(0,'sample_id',TIDS); o.to_csv(name,index=False); return o
if __name__=='__main__':
    o=gravel_q(sys.argv[1],sys.argv[2]); b=pd.read_csv(sys.argv[1])
    print(o.round(1).to_string()); print('EMD vs base:',emd(b[COLS].values,o[COLS].values).round(2))
