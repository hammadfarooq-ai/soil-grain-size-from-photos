import numpy as np, pandas as pd, os, glob, re, unicodedata, cv2, time, torch, timm, warnings; warnings.filterwarnings('ignore')
from PIL import Image
torch.set_num_threads(os.cpu_count())
D=glob.glob('/kaggle/input/**/Training_labels_updated.csv',recursive=True)[0].rsplit('/',1)[0]+'/'
tr=pd.read_csv(D+'Training_labels_updated.csv'); ss=pd.read_csv(D+'sample_submission.csv'); PP=pd.read_csv(D+'ppm_updated.csv').set_index('phone')
COLS=[c for c in tr.columns if c!='sample_id']
IMGS=sorted(p for p in glob.glob(D+'**/*.*',recursive=True) if p.lower().endswith(('.jpg','.jpeg','.png')))
def norm(s): s=s.replace('ü','ue').replace('Ü','Ue'); s=unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode(); return re.sub(r'[^a-z0-9]','',s.lower())
def camname(b):
    f=norm(b)
    if f.startswith('iphone14'): return 'iPhone 14'
    if f.startswith('iphone16'): return 'iPhone 16'
    if 'fusion' in f: return 'Motorola Edge 60 Fusion'
    if 'motorola' in f: return 'Motorola Edge'
    if 'samsung' in f: return 'Samsung A52'
    raise ValueError(b)
TEST_IDS=ss.sample_id.tolist()
def sid_of(p):
    b=os.path.basename(p)
    if 'Test' in p:
        s=norm(re.sub(r'\s*\(\d+\)','',os.path.splitext(b)[0]))
        c=[t for t in TEST_IDS if norm(t) in s]; return max(c,key=len) if c else None
    m=re.search(r'_([A-Z]\d{3})_\d+\.',b); return m.group(1) if m else None
META=pd.DataFrame({'path':IMGS}); META['sid']=META.path.map(sid_of); META['cam']=META.path.map(lambda p:camname(os.path.basename(p))); META['test']=META.path.str.contains('Test')
print(META.groupby('test').sid.nunique().to_dict(), META.sid.isna().sum(), sorted(set(TEST_IDS)-set(META.sid)), sorted(set(tr.sample_id)-set(META.sid)))
TP=4.5; CROP=0.15
def load(p,cam):
    im=Image.open(p).convert('RGB'); w,h=im.size; r=PP.loc[cam]
    ppm=r.ppm*max(w,h)/max(r.width,r.height); s=TP/ppm
    im=im.resize((round(w*s),round(h*s)),Image.LANCZOS)
    a=np.asarray(im).astype(np.float32)/255; H,W=a.shape[:2]
    return a[int(H*CROP):int(H*(1-CROP)),int(W*CROP):int(W*(1-CROP))],ppm
EDG=[0.44,0.7,1.1,1.8,2.8,4.5,7,11,18,28,56]
def pspec(g):
    g=g-g.mean(); H,W=g.shape; n=min(H,W,1024); y0=(H-n)//2; x0=(W-n)//2
    c=g[y0:y0+n,x0:x0+n]*np.outer(np.hanning(n),np.hanning(n)); F=np.abs(np.fft.fft2(c))**2
    fy=np.fft.fftfreq(n)[:,None]; fx=np.fft.fftfreq(n)[None,:]; fr=np.hypot(fy,fx); lam=1/np.maximum(fr,1e-9)/TP
    tot=F[(lam>=EDG[0])&(lam<EDG[-1])].sum()
    return [np.log(F[(lam>=a)&(lam<b)].sum()/tot+1e-12) for a,b in zip(EDG[:-1],EDG[1:])]+[np.log(tot/n**2+1e-12)]
RMM=[0.35,0.7,1.4,2.8,5.6,11,22]
def gran(g):
    sd=g.std()+1e-6; b=g.mean(); fo=[];fc=[];fa=[]
    for rmm in RMM:
        rp=rmm*TP; f=1
        while rp/f>10: f*=2
        gs=cv2.resize(g,(g.shape[1]//f,g.shape[0]//f),interpolation=cv2.INTER_AREA) if f>1 else g
        k=max(1,int(round(rp/f))); K=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1))
        o=cv2.morphologyEx(gs,cv2.MORPH_OPEN,K); c=cv2.morphologyEx(gs,cv2.MORPH_CLOSE,K)
        fo.append((b-o.mean())/sd); fc.append((c.mean()-b)/sd); fa.append(np.abs(gs-cv2.GaussianBlur(gs,(0,0),k)).mean()/sd)
    return fo+fc+fa
def color(a):
    lab=cv2.cvtColor(a,cv2.COLOR_RGB2LAB).reshape(-1,3); hsv=cv2.cvtColor(a,cv2.COLOR_RGB2HSV).reshape(-1,3)
    q=np.percentile(lab[:,0],[5,25,50,75,95])
    return list(lab.mean(0))+list(lab.std(0))+list(q)+[hsv[:,1].mean(),hsv[:,1].std()]
MODELS={'cnx':'convnext_tiny.fb_in22k','dino':'vit_small_patch14_dinov2.lvd142m'}
NETS={}
for k,m in MODELS.items():
    kw={'img_size':224} if 'dino' in m else {}
    NETS[k]=timm.create_model(m,pretrained=True,num_classes=0,**kw).eval()
MEAN=np.array([0.485,0.456,0.406],np.float32); STD=np.array([0.229,0.224,0.225],np.float32)
def tiles(a,T=224,maxn=24):
    H,W=a.shape[:2]; ys=np.linspace(0,max(H-T,0),max(1,int(np.ceil(H/T)))).astype(int); xs=np.linspace(0,max(W-T,0),max(1,int(np.ceil(W/T)))).astype(int)
    t=[a[y:y+T,x:x+T] for y in ys for x in xs]; t=[x for x in t if x.shape[:2]==(T,T)]
    if len(t)>maxn: t=[t[i] for i in np.linspace(0,len(t)-1,maxn).astype(int)]
    return np.stack(t)
@torch.no_grad()
def deep(a):
    out={}
    for sc,aa in [('s1',a),('s2',cv2.resize(a,(a.shape[1]//2,a.shape[0]//2),interpolation=cv2.INTER_AREA))]:
        x=torch.from_numpy(((tiles(aa)-MEAN)/STD).transpose(0,3,1,2).copy())
        for k,net in NETS.items(): out[k+'_'+sc]=net(x).mean(0).numpy()
    return out
ROWS=[]; t0=time.time()
for i,r in META.iterrows():
    a,ppm=load(r.path,r.cam); g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    d={'hand_ps':np.array(pspec(g)),'hand_gr':np.array(gran(g)),'hand_col':np.array(color(a))}; d.update(deep(a))
    d.update(sid=r.sid,test=r.test,cam=r.cam,ppm=ppm,shape=a.shape[:2]); ROWS.append(d)
    if i%20==0: print(i,round(time.time()-t0),a.shape,end=' | ')
import pickle; pickle.dump((META,ROWS),open('/kaggle/working/feats.pkl','wb')); print('done',round(time.time()-t0))
