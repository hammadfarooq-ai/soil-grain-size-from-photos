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

import torch, timm
dev='cuda' if torch.cuda.is_available() else 'cpu'; print(dev,flush=True)
net=timm.create_model('vit_large_patch14_dinov2.lvd142m',pretrained=True,num_classes=0,img_size=224).eval().to(dev).half()
MEAN=np.array([0.485,0.456,0.406],np.float32); STD=np.array([0.229,0.224,0.225],np.float32)
DG=np.round(2**np.arange(0.5,5.01,0.5),3)   # 1.41 .. 32 mm
T=224
@torch.no_grad()
def featd(a,d,rng,K):
    s=K/(d*TP); H,W=a.shape[:2]; h2,w2=max(1,int(round(H*s))),max(1,int(round(W*s)))
    b=cv2.resize(a,(w2,h2),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC)
    if h2<T or w2<T:
        ph,pw=max(0,T-h2),max(0,T-w2); b=cv2.copyMakeBorder(b,ph//2,ph-ph//2,pw//2,pw-pw//2,cv2.BORDER_REFLECT)
    H2,W2=b.shape[:2]; n=int(min(16,max(4,(H2*W2)/(T*T)*3)))
    ys=rng.integers(0,H2-T+1,n); xs=rng.integers(0,W2-T+1,n)
    t=np.stack([b[y:y+T,x:x+T] for y,x in zip(ys,xs)]); rot=rng.integers(0,4,n)
    t=np.stack([np.rot90(x,k) for x,k in zip(t,rot)])
    x=torch.from_numpy(((t-MEAN)/STD).transpose(0,3,1,2).copy()).to(dev).half()
    f=net.forward_features(x); cls=f[:,0]; pm=f[:,1:].mean(1)
    return torch.cat([cls,pm],1).float().mean(0).cpu().numpy(), (h2<T or w2<T)
OUT=[]; t0=time.time(); rng=np.random.default_rng(0)
for i,p in enumerate(IMGS):
    b=os.path.basename(p); cam=camname(b); sid=sid_of(p); test='Test' in p
    a=load(p,cam)
    for d in DG:
        for K in [24,40]:
            f,padded=featd(a,d,rng,K); OUT.append(dict(sid=sid,test=test,d=float(d),K=K,f=f.astype(np.float16),pad=padded))
    if i%10==0: print(i,round(time.time()-t0),flush=True)
pickle.dump(OUT,open('/kaggle/working/eqdino2.pkl','wb')); print('done',round(time.time()-t0))
