import numpy as np, pandas as pd, os, glob, re, unicodedata
from PIL import Image, ImageDraw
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
    m=re.search(r'_([A-Z]\d{3})_\d+\.',b); return m.group(1)
os.makedirs('/kaggle/working/v',exist_ok=True)
def bar(im,ppm_disp,mm=50):
    d=ImageDraw.Draw(im); L=int(mm*ppm_disp); d.rectangle([10,im.height-30,10+L,im.height-18],fill=(255,0,0)); d.text((12,im.height-45),f'{mm} mm',fill=(255,0,0))
done=set()
for p in IMGS:
    sid=sid_of(p); key=sid
    if key in done: continue
    done.add(key)
    im=Image.open(p).convert('RGB'); w,h=im.size; r=PP.loc[camname(os.path.basename(p))]; ppm=r.ppm*max(w,h)/max(r.width,r.height)
    s=1000/max(w,h); t=im.resize((int(w*s),int(h*s))); bar(t,ppm*s,50); t.save(f'/kaggle/working/v/{norm(sid)}_full.jpg',quality=85)
    # crop 100mm x 100mm centered at 5 px/mm (500x500)
    s2=5/ppm; c=im.resize((int(w*s2),int(h*s2)),Image.LANCZOS); cx,cy=c.width//2,c.height//2
    c=c.crop((cx-250,cy-250,cx+250,cy+250)); bar(c,5,20); c.save(f'/kaggle/working/v/{norm(sid)}_crop5.jpg',quality=90)
    print(sid, os.path.basename(p), (w,h), round(ppm,2))
