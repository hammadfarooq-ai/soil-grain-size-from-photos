import sys; sys.path.insert(0,'v2')
from prep import *
LAGS=np.arange(1,41)
def acf(g):
    g=g.astype(np.float32); g=g-cv2.GaussianBlur(g,(0,0),30); g=(g-g.mean())/g.std()
    F=np.fft.rfft2(g); P=np.fft.irfft2(F*np.conj(F),s=g.shape)/g.size
    r=[]
    for l in LAGS: r.append(0.25*(P[0,l]+P[l,0]+P[0,-l]+P[-l,0]))
    return np.array(r)
def sample_acf(sid, s=1.0, n=6, R=768, seed=0):
    rng=np.random.default_rng(seed); out=[]
    for p in IMGS:
        if 'Test' not in p or sid_of(p)!=sid: continue
        a,ppm,cam,ppm0=load_base(p,1.0); g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
        if s!=1: g=cv2.resize(g,(round(g.shape[1]/s),round(g.shape[0]/s)),interpolation=cv2.INTER_AREA)
        H,W=g.shape
        for k in range(n):
            y=rng.integers(0,H-R); x=rng.integers(0,W-R); out.append(acf(g[y:y+R,x:x+R]))
    return np.mean(out,0), ppm/s
def half_lag(c, lvl=0.5):
    i=np.argmax(c<lvl); return np.interp(lvl, [c[i],c[i-1]], [LAGS[i],LAGS[i-1]]) if i>0 else np.nan
if __name__=='__main__':
    import pandas as pd, pickle
    SAND=[s for s in pd.read_csv('data/sample_submission.csv').sample_id if 'Airbus' in s or 'Kleinkummerfeld' in s]
    res={}
    for sid in SAND:
        c,ppm=sample_acf(sid); res[(sid,1.0)]=(c,ppm)
        print(sid[4:].ljust(22),'lag@0.5 %.2f px = %.3f mm  lag@0.2 %.2f px'%(half_lag(c),half_lag(c)/ppm,half_lag(c,0.2)), flush=True)
    for sid in ['HPC_Kleinkummerfeld 2-3','HPC_Kleinkummerfeld 2-2']:
        for s in [1.5,2,2.5,3]:
            c,ppm=sample_acf(sid,s); res[(sid,s)]=(c,ppm)
            print(sid[4:].ljust(22),'down',s,'lag@0.5 %.2f px  lag@0.2 %.2f'%(half_lag(c),half_lag(c,0.2)), flush=True)
    pickle.dump(res,open('pipeline/acf.pkl','wb'))
