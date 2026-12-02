# === Stage 1: physical-scale features (CPU) ===
import numpy as np, pandas as pd, os, glob, re, unicodedata, cv2, time, pickle
from PIL import Image
D=glob.glob('/kaggle/input/**/Training_labels_updated.csv',recursive=True)[0].rsplit('/',1)[0]+'/'
ss=pd.read_csv(D+'sample_submission.csv'); PP=pd.read_csv(D+'ppm_updated.csv').set_index('phone')
IMGS=sorted(p for p in glob.glob(D+'**/*.*',recursive=True) if p.lower().endswith(('.jpg','.jpeg','.png')))
def norm(s): s=s.replace('ü','ue'); s=unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode(); return re.sub(r'[^a-z0-9]','',s.lower())
def camname(b):
    f=norm(b)
    if f.startswith('iphone14'): return 'iPhone 14'
    if f.startswith('iphone16'): return 'iPhone 16'
    if 'fusion' in f: return 'Motorola Edge 60 Fusion'
    if 'motorola' in f: return 'Motorola Edge'
    return 'Samsung A52'
def sid_of(p):
    b=os.path.basename(p)
    if 'Test' in p:
        s=norm(re.sub(r'\s*\(\d+\)','',os.path.splitext(b)[0])); c=[t for t in ss.sample_id if norm(t) in s]; return max(c,key=len)
    return re.search(r'_([A-Z]\d{3})_\d+\.',b).group(1)
TP=4.5
SC=0.25*2**(np.arange(0,17)/2)   # grain diameters (mm) 0.25 .. 64
def load(p,cam):
    im=Image.open(p).convert('RGB'); w,h=im.size; r=PP.loc[cam]; ppm=r.ppm*max(w,h)/max(r.width,r.height); s=TP/ppm
    a=np.asarray(im.resize((round(w*s),round(h*s)),Image.LANCZOS)).astype(np.float32)/255
    g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY); H,W=g.shape
    # trim dark tray borders
    rm=g.mean(1); cm=g.mean(0); thr=0.55*np.median(g)
    r0=0
    while r0<H*0.25 and rm[r0]<thr: r0+=1
    r1=H
    while r1>H*0.75 and rm[r1-1]<thr: r1-=1
    c0=0
    while c0<W*0.25 and cm[c0]<thr: c0+=1
    c1=W
    while c1>W*0.75 and cm[c1-1]<thr: c1-=1
    m=int(3*TP)  # 3 mm safety margin
    return a[r0+m:r1-m,c0+m:c1-m]
def morph(img,d_mm,op):
    rp=d_mm*TP/2; f=1
    while rp/f>8: f*=2
    x=cv2.resize(img,(img.shape[1]//f,img.shape[0]//f),interpolation=cv2.INTER_AREA) if f>1 else img
    k=max(1,int(round(rp/f))); K=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1))
    return cv2.morphologyEx(x,op,K)
def binary_gran(mask):
    tot=mask.mean()+1e-9; return [ (morph(mask,d,cv2.MORPH_OPEN)>0.5).mean()/tot for d in SC ]
def gray_gran(g):
    b=g.mean(); sd=g.std()+1e-6
    o=[(b-morph(g,d,cv2.MORPH_OPEN).mean())/sd for d in SC]; c=[(morph(g,d,cv2.MORPH_CLOSE).mean()-b)/sd for d in SC]
    return o,c
def pspec_cum(g):
    g=g-g.mean(); H,W=g.shape; n=min(H,W); y0=(H-n)//2; x0=(W-n)//2
    c=g[y0:y0+n,x0:x0+n]*np.outer(np.hanning(n),np.hanning(n)); F=np.abs(np.fft.fft2(c))**2
    fr=np.hypot(np.fft.fftfreq(n)[:,None],np.fft.fftfreq(n)[None,:]); lam=1/np.maximum(fr,1e-9)/TP
    ok=(lam>=0.5)&(lam<=n/TP/2); tot=F[ok].sum()
    return [F[ok&(lam>=d)].sum()/tot for d in SC], float(np.log(tot/n**2))
def color(a):
    lab=cv2.cvtColor(a,cv2.COLOR_RGB2LAB).reshape(-1,3); hsv=cv2.cvtColor(a,cv2.COLOR_RGB2HSV).reshape(-1,3)
    return list(lab.mean(0))+list(lab.std(0))+list(np.percentile(lab[:,0],[5,25,50,75,95]))+[hsv[:,1].mean(),hsv[:,1].std()]

def adaptive_gran(ge,q,sign):
    out=[]; H,W=ge.shape
    for d in SC:
        rp=d*TP/2; f=1
        while rp/f>8: f*=2
        x=cv2.resize(ge,(W//f,H//f),interpolation=cv2.INTER_AREA) if f>1 else ge
        bl=cv2.GaussianBlur(x,(0,0),max(1.0,1.5*d*TP/f))
        m=((sign*(x-bl))>q).astype(np.float32); tot=m.mean()+1e-9
        k=max(1,int(round(rp/f))); K=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1))
        out.append((cv2.morphologyEx(m,cv2.MORPH_OPEN,K)>0.5).mean()/tot)
    return out
def edge_free(ge):
    # fraction of area whose distance to nearest strong edge >= d/2  (edges from Canny on smoothed image)
    out=[]
    for sg in [1.0,2.0]:
        gb=cv2.GaussianBlur(ge,(0,0),sg*TP/2); u=(gb*255).astype(np.uint8); v=np.median(u)
        e=cv2.Canny(u,int(max(0,0.5*v*0.33)),int(min(255,0.5*v*1.0)))
        dt=cv2.distanceTransform((e==0).astype(np.uint8),cv2.DIST_L2,5)/TP
        out.append([float((dt>=d/2).mean()) for d in SC])
    return out
ROWS=[]; t0=time.time()
for i,p in enumerate(IMGS):
    b=os.path.basename(p); cam=camname(b); a=load(p,cam); g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    ge=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply((g*255).astype(np.uint8)).astype(np.float32)/255
    d={'sid':sid_of(p),'test':'Test' in p,'cam':cam,'shape':g.shape,'color':np.array(color(a))}
    loc=cv2.GaussianBlur(ge,(0,0),8*TP)
    for q in [0.0,0.03,0.06]: d[f'bg_{q}']=np.array(binary_gran(((ge-loc)>q).astype(np.float32)))
    d['bg_dark']=np.array(binary_gran(((loc-ge)>0.06).astype(np.float32)))
    for thr in [40,50,60]: d[f'bgo_{thr}']=np.array(binary_gran((ge>np.percentile(ge,thr)).astype(np.float32)))
    for q in [0.0,0.03]:
        d[f'ab_{q}']=np.array(adaptive_gran(ge,q,1)); d[f'ad_{q}']=np.array(adaptive_gran(ge,q,-1))
    ef=edge_free(ge); d['ef1']=np.array(ef[0]); d['ef2']=np.array(ef[1])
    o,c=gray_gran(ge); d['gg_o']=np.array(o); d['gg_c']=np.array(c)
    ps,lt=pspec_cum(ge); d['ps_cum']=np.array(ps); d['ps_logtot']=lt
    # edge density at scales (specific surface)
    for s in [0.5,1,2,4]:
        gb=cv2.GaussianBlur(ge,(0,0),s*TP/2); gx=cv2.Sobel(gb,cv2.CV_32F,1,0); gy=cv2.Sobel(gb,cv2.CV_32F,0,1); d[f'grad_{s}']=float(np.hypot(gx,gy).mean())
    ROWS.append(d)
    if i%20==0: print(i,round(time.time()-t0),g.shape,end=' | ',flush=True)
pickle.dump({'SC':SC,'ROWS':ROWS},open('/kaggle/working/feats3.pkl','wb')); print('done',round(time.time()-t0))

# === Stage 2: scale-equivariant pooled model ===
import pickle, numpy as np, pandas as pd, warnings, sys; warnings.filterwarnings('ignore')
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
import os
F2=pickle.load(open('/kaggle/working/feats3.pkl','rb')); SC=F2['SC']; df=pd.DataFrame(F2['ROWS'])
tr=pd.read_csv(D+'Training_labels_updated.csv'); COLS=[c for c in tr.columns if c!='sample_id']
X=np.array([0.002,0.0063,0.02,0.063,0.2,0.63,2,6.3,20,63,200]); DL=np.diff(np.log10(X))
def emd(y,p): e=np.abs(y-p); return ((e[:,1:]+e[:,:-1])/2*DL).sum(1)
def mono(p): p=np.clip(p,0,100); p=np.maximum.accumulate(p,axis=1); p[:,-1]=100; return p
sids=tr.sample_id.values; Y=tr[COLS].values.astype(float); n=len(sids)
ss=pd.read_csv(D+'sample_submission.csv'); tids=ss.sample_id.values
CURVES=[c for c in df.columns if c.startswith(('bg_','bgo_','gg_','ps_cum','ab_','ad_','ef'))]
SCAL=['ps_logtot','grad_0.5','grad_1','grad_2','grad_4']
def agg(ids,test):
    d=df[df.test==test]; out={}
    for c in CURVES+['color']: out[c]=np.stack([np.stack(d[d.sid==s][c].values).mean(0) for s in ids])
    for c in SCAL: out[c]=np.array([d[d.sid==s][c].mean() for s in ids])
    return out
A=agg(sids,False); AT=agg(tids,True)
lsc=np.log(SC)
def at_scale(curve,d):  # interpolate curve (n x len(SC)) at diameter d (log), clamp
    return np.array([np.interp(np.log(d),lsc,row) for row in curve])
MULT=[1/8,1/4,1/2,1,2]
def scale_feats(A,d,curves):
    return np.column_stack([at_scale(A[c],d*m) for c in curves for m in MULT])
COARSE=[0.63,2,6.3,20,63]; CI={0.63:5,2:6,6.3:7,20:8,63:9}
def logit(p): p=np.clip(p/100,0.01,0.99); return np.log(p/(1-p))
def sig(z): return 100/(1+np.exp(-z))
def coarse_fit_pred(Atr,Ytr,Ate,curves,alpha,use_d=True):
    Xs=[];ys=[]
    for d in COARSE:
        f=scale_feats(Atr,d,curves); 
        if use_d: f=np.column_stack([f,np.full(len(f),np.log10(d))])
        Xs.append(f); ys.append(logit(Ytr[:,CI[d]]))
    Xs=np.vstack(Xs); ys=np.concatenate(ys); sc=StandardScaler().fit(Xs); m=Ridge(alpha=alpha).fit(sc.transform(Xs),ys)
    out={}
    for d in COARSE:
        f=scale_feats(Ate,d,curves)
        if use_d: f=np.column_stack([f,np.full(len(f),np.log10(d))])
        out[d]=sig(m.predict(sc.transform(f)))
    return out
def fine_ratio(Atr,Ytr,Ate,mode,k=5):
    R=Ytr[:,:6]/np.maximum(Ytr[:,[6]],1)  # F(d)/F(2mm) for d<=0.63
    if mode=='median': return np.tile(np.median(R,0),(len(Ate['color']),1))
    Xtr=np.column_stack([Atr['color'],scale_feats(Atr,1,['gg_o','gg_c','ps_cum'])]); Xte=np.column_stack([Ate['color'],scale_feats(Ate,1,['gg_o','gg_c','ps_cum'])])
    sc=StandardScaler().fit(Xtr); a=sc.transform(Xtr); b=sc.transform(Xte)
    if mode=='knn':
        dd=((b[:,None]-a[None])**2).sum(-1)**.5; idx=np.argsort(dd,1)[:,:k]; w=1/(np.take_along_axis(dd,idx,1)+1e-6); return (R[idx]*w[...,None]).sum(1)/w.sum(1,keepdims=True)
    if mode=='ridge': return np.clip(Ridge(alpha=k).fit(a,R).predict(b),0,1.2)
def full_pred(Atr,Ytr,Ate,curves,alpha,fmode,fk,use_d=True):
    c=coarse_fit_pred(Atr,Ytr,Ate,curves,alpha,use_d); nte=len(Ate['color'])
    P=np.zeros((nte,11)); P[:,10]=100
    for d in [2,6.3,20,63]: P[:,CI[d]]=c[d]
    r=fine_ratio(Atr,Ytr,Ate,fmode,fk); P[:,:6]=r*P[:,[6]]
    return mono(P), c[0.63]
def sub(A,idx): return {k:v[idx] for k,v in A.items()}
def loo(curves,alpha,fmode,fk,use_d=True):
    P=np.zeros_like(Y)
    for i in range(n):
        m=np.arange(n)!=i; P[i]=full_pred(sub(A,m),Y[m],sub(A,[i]),curves,alpha,fmode,fk,use_d)[0][0]
    return emd(Y,P), P

e,_=loo(CURVES,1,'ridge',10,False); print('LOO EMD',round(e.mean(),3))
P,_=full_pred(A,Y,AT,CURVES,1,'ridge',10,False)
out=pd.DataFrame(P.round(2),columns=COLS); out.insert(0,'sample_id',tids); out.to_csv('/kaggle/working/submission.csv',index=False); print(out)
