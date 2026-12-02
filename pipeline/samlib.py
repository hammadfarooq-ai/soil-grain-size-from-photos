import sys; sys.path.insert(0,'v2')
from model import *
S=pd.DataFrame(pickle.load(open(HERE+'/../out_sam3/sam3_0.pkl','rb'))+pickle.load(open(HERE+'/../out_sam3/sam3_1.pkl','rb')))
LB=np.arange(-3,8.01,0.5)   # log2 size (mm) bin edges 0.125 .. 256 mm
def density(sid, key='gq', size='minor', lo=14, hi=320, test=None):
    """area fraction per log2-mm bin, averaged over the rungs/tiles in which the bin is well resolved"""
    d_=S[S.sid==sid]; num=np.zeros(len(LB)-1); den=np.zeros(len(LB)-1)
    for r in d_.itertuples():
        g=getattr(r,key); up=r.ppm*r.f   # upsampled px per mm
        cen=(LB[:-1]+LB[1:])/2; ok=(2**LB[:-1]*up>=lo)&(2**LB[1:]*up<=hi)
        if len(g):
            sz=g[:,1] if size=='minor' else np.sqrt(4*g[:,0]/np.pi)
            keep=~((g[:,3]>0)&(g[:,2]/np.maximum(g[:,1],1e-3)>4))
            h,_=np.histogram(np.log2(sz[keep]/up),LB,weights=g[keep,0]/(r.H*r.W))
        else: h=np.zeros(len(LB)-1)
        num[ok]+=h[ok]; den[ok]+=1
    return np.where(den>0,num/np.maximum(den,1),np.nan)
def coarser(sid, d, **kw):
    a=density(sid,**kw); a=np.nan_to_num(a)
    # fraction of area in grains >= d (mm): bins above, partial bin linear in log
    l=np.log2(d); w=np.clip((LB[1:]-l)/(LB[1:]-LB[:-1]),0,1); return float((a*w).sum())
