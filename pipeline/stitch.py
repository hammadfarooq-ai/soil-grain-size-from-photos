import sys; sys.path.insert(0,'v2')
from seg5 import *
from scipy.stats import norm as N
from scipy.optimize import least_squares
LE=np.arange(-3.0,1.51,0.25)            # log2 mm bin edges 0.125..2.83
WIN={'samq4':(4,7,64),'samq8':(8,3.5,16),'sams4':(4,7,64),'sams8':(8,3.5,16)}
def absdens(sid,key,size=1,ml=True):
    rows=META[META.sid==sid]; h=np.zeros(len(LE)-1); A=0
    for r in rows.itertuples():
        g,c,a=grains(r.tag,key); hh,_=np.histogram(np.log2(g[:,size]/r.ppm),LE,weights=g[:,0]*(g[:,4] if ml else 1)); h+=hh; A+=a
    return h/A
def stitched(sid,keys=('samq4','samq8'),size=1):
    ppm=META[META.sid==sid].ppm.iloc[0]; D=np.full(len(LE)-1,np.nan)
    for k in keys:
        _,lo,hi=WIN[k]; d=absdens(sid,k,size); px0=2**LE[:-1]*ppm; px1=2**LE[1:]*ppm; ok=(px0>=lo)&(px1<=hi)
        D[ok]=np.fmax(D[ok],d[ok])
    return D
def fitlog(D,dmin=0.2,dmax=2.0):
    c=(LE[:-1]+LE[1:])/2; ok=~np.isnan(D)&(2**c>=dmin)&(2**c<=dmax)
    def res(p):
        A,mu,s=p; m=A*(N.cdf((LE[1:]-mu)/s)-N.cdf((LE[:-1]-mu)/s)); return (m[ok]-D[ok])/np.sqrt(np.maximum(D[ok],0.005))
    r=least_squares(res,[1,-1,0.8],bounds=([0,-4,0.2],[5,2,3])); return r.x
if __name__=='__main__':
    v=pd.read_csv('submission_v32.csv').set_index('sample_id')
    for keys in [('samq4','samq8'),('sams4','sams8'),('samq4',)]:
      print(keys)
      for sid in sorted(META.sid.unique()):
        D=stitched(sid,keys); A,mu,s=fitlog(D)
        F=lambda d:100*N.cdf((np.log2(d)-mu)/s)
        print(' ',sid[4:].ljust(22),f'A {A:.2f} d50 {2**mu:.3f} sig(phi) {s:.2f}', ' F(.063,.2,.63,2)=',' '.join(f'{F(d):5.1f}' for d in [0.063,0.2,0.63,2]),'  v32:',v.loc[sid,['0.063','0.2','0.63','2']].values.round(1))
