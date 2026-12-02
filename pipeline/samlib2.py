import sys; sys.path.insert(0,'v2')
from model import *
import glob
def loadS(pat): return pd.DataFrame(sum([pickle.load(open(f,'rb')) for f in sorted(glob.glob(HERE+'/../'+pat))],[]))
LB=np.arange(-3.5,8.01,0.5)
def density(d_, key='gb', size='eq', lo=14, hi=520, filt=None):
    num=np.zeros(len(LB)-1); den=np.zeros(len(LB)-1)
    for r in d_.itertuples():
        g=getattr(r,key); up=r.ppm*r.f; ok=(2**LB[:-1]*up>=lo)&(2**LB[1:]*up<=hi)
        if len(g):
            sz=g[:,1] if size=='minor' else np.sqrt(4*g[:,0]/np.pi)
            keep=~((g[:,3]>0)&(g[:,2]/np.maximum(g[:,1],1e-3)>4))
            if filt is not None: keep&=filt(g,r)
            h,_=np.histogram(np.log2(sz[keep]/up),LB,weights=g[keep,0]/(r.H*r.W))
        else: h=np.zeros(len(LB)-1)
        num[ok]+=h[ok]; den[ok]+=1
    return np.where(den>0,num/np.maximum(den,1),np.nan)
def coarser(a,d):
    a=np.nan_to_num(a); l=np.log2(d); w=np.clip((LB[1:]-l)/(LB[1:]-LB[:-1]),0,1); return float((a*w).sum())
