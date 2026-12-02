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

import subprocess, torch
print('cuda',torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
subprocess.run('pip install -q segment-anything',shell=True)
ck='/kaggle/working/sam_vit_h.pth'
subprocess.run(f'wget -q https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth -O {ck}',shell=True)
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
sam=sam_model_registry['vit_h'](checkpoint=ck).cuda().eval()
gen=SamAutomaticMaskGenerator(sam,points_per_side=48,points_per_batch=96,pred_iou_thresh=0.78,stability_score_thresh=0.86,
                              crop_n_layers=1,crop_n_points_downscale_factor=2,min_mask_region_area=12,box_nms_thresh=0.6)
def props(m):
    ys,xs=np.nonzero(m); a=len(ys)
    if a<6: return None
    cy,cx=ys.mean(),xs.mean(); c=np.cov(np.vstack([xs,ys]))
    ev=np.sort(np.linalg.eigvalsh(c))[::-1]; maj=4*np.sqrt(max(ev[0],1e-6)); mino=4*np.sqrt(max(ev[1],1e-6))
    cnt,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); rect=cv2.minAreaRect(max(cnt,key=cv2.contourArea))
    H,W=m.shape; border=(ys.min()==0) or (xs.min()==0) or (ys.max()==H-1) or (xs.max()==W-1)
    return a,mino,maj,min(rect[1]),max(rect[1]),border,cx,cy
os.makedirs('/kaggle/working/vis',exist_ok=True)
OUT=[]; t0=time.time()
for i,p in enumerate(IMGS):
    b=os.path.basename(p); cam=camname(b); sid=sid_of(p); test='Test' in p
    a=load(p,cam); img=(np.clip(a,0,1)*255).astype(np.uint8); H,W=img.shape[:2]
    with torch.inference_mode(): ms=gen.generate(img)
    ms=[m for m in ms if m['area']<0.15*H*W]
    ms.sort(key=lambda m:-(m['predicted_iou']*m['stability_score']))
    occ=np.zeros((H,W),bool); grains=[]
    for m in ms:
        seg=m['segmentation']; ov=(seg&occ).sum()
        if ov>0.2*seg.sum(): continue
        seg=seg&~occ; pr=props(seg)
        if pr is None: continue
        occ|=seg; grains.append(pr+(float(m['predicted_iou']),float(m['stability_score'])))
    OUT.append(dict(path=b,sid=sid,test=test,cam=cam,H=H,W=W,tp=TP,grains=np.array(grains,dtype=np.float32),cover=float(occ.mean())))
    if i%12==0:
        vis=img.copy(); rng=np.random.default_rng(0)
        lab=np.zeros((H,W),np.int32)
        for m in ms[:0]: pass
        ov=np.zeros_like(img)
        occ2=np.zeros((H,W),bool)
        for m in ms:
            seg=m['segmentation']
            if (seg&occ2).sum()>0.2*seg.sum(): continue
            seg=seg&~occ2; occ2|=seg; ov[seg]=rng.integers(40,255,3)
        vis=(0.55*img+0.45*ov).astype(np.uint8); Image.fromarray(vis).save(f'/kaggle/working/vis/{norm(sid)}_{i}.jpg',quality=80)
    print(i,sid,len(grains),round(occ.mean(),2),round(time.time()-t0),flush=True)
    if i%20==0: pickle.dump(OUT,open('/kaggle/working/sam_grains.pkl','wb'))
pickle.dump(OUT,open('/kaggle/working/sam_grains.pkl','wb')); os.remove(ck); print('done',round(time.time()-t0))
