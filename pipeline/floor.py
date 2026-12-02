import sys; sys.path.insert(0,'v2')
from model import *
SAND=[s for s in TIDS if 'Airbus' in s or 'Kleinkummerfeld' in s]
def floor(base, name, f063=1.0, f02=3.0):
    """sands: washed-fines floor at 0.063 mm and fine-sand floor at 0.2 mm (train sands have heavier fine tails than lognormal);
    bins below 0.063 stay 0 as in the sieve-only training labels"""
    B=pd.read_csv(base).set_index('sample_id')[COLS].copy()
    for s in SAND:
        B.loc[s,'0.063']=max(B.loc[s,'0.063'],f063); B.loc[s,'0.2']=max(B.loc[s,'0.2'],f02)
    M=mono(B.loc[TIDS].values); o=pd.DataFrame(M.round(2),columns=COLS); o.insert(0,'sample_id',TIDS); o.to_csv(name,index=False); return o
if __name__=='__main__':
    o=floor(sys.argv[1],sys.argv[2],*map(float,sys.argv[3:])); b=pd.read_csv(sys.argv[1])
    print(o.set_index('sample_id').loc[SAND,['0.02','0.063','0.2','0.63']]); print('EMD vs base:',dict(zip([t[4:16] for t in TIDS],emd(b[COLS].values,o[COLS].values).round(2))))
