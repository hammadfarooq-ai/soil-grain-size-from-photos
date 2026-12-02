import sys; sys.path.insert(0,'v2')
from stitch import *
from model import X, COLS, TIDS, mono, emd
SAND=[s for s in TIDS if 'Airbus' in s or 'Kleinkummerfeld' in s]
def stitched_curve(sid, F2, keys=('samq4','samq8'), mu_shift=0.0, s_mult=1.0):
    A,mu,s=fitlog(stitched(sid,keys)); mu+=mu_shift; s*=s_mult
    z=lambda d: N.cdf((np.log2(d)-mu)/s)
    return np.array([100*F2/100*z(d)/z(2.0) for d in X if d<2])
def build4(base, name, w=1.0, **kw):
    B=pd.read_csv(base).set_index('sample_id')[COLS].copy()
    for sid in SAND:
        old=B.loc[sid].values.copy(); n=(X<2).sum(); new=old.copy(); new[:n]=stitched_curve(sid, old[n], **kw)
        B.loc[sid]=(1-w)*old+w*new
    M=mono(B.loc[TIDS].values); o=pd.DataFrame(M.round(2),columns=COLS); o.insert(0,'sample_id',TIDS)
    if name: o.to_csv(name,index=False)
    return o
if __name__=='__main__':
    base=sys.argv[1]; name=sys.argv[2]; w=float(sys.argv[3]) if len(sys.argv)>3 else 1.0
    o=build4(base,name,w); b=pd.read_csv(base)
    print(o.round(1).to_string())
    print('EMD vs base per row:', emd(b[COLS].values, o[COLS].values).round(1))
