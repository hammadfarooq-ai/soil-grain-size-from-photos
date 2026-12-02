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

import subprocess, json, torch
subprocess.run('pip install -q qwen-vl-utils',shell=True)
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
MID='Qwen/Qwen2.5-VL-7B-Instruct'
ng=torch.cuda.device_count(); print('gpus',ng,[torch.cuda.get_device_name(i) for i in range(ng)],flush=True)
model=Qwen2_5_VLForConditionalGeneration.from_pretrained(MID,torch_dtype=torch.float16,device_map='auto').eval()
proc=AutoProcessor.from_pretrained(MID,min_pixels=256*28*28,max_pixels=1280*28*28)
Q=("This is a top-down photo of a soil sample spread in a tray, taken from 21 cm above. The photo covers about {w:.0f} mm x {h:.0f} mm "
   "(so the image width is {w:.0f} mm). You are an experienced geotechnical engineer. Estimate the particle size distribution of the WHOLE soil sample "
   "(by mass, as a laboratory sieve and sedimentation analysis would report it), remembering that fine particles are often hidden under or stuck to larger grains. "
   "Give mass percentages for these fractions (DIN EN ISO 14688-1), which must sum to 100: "
   "clay (<0.002 mm), fine_silt (0.002-0.0063), medium_silt (0.0063-0.02), coarse_silt (0.02-0.063), fine_sand (0.063-0.2), medium_sand (0.2-0.63), "
   "coarse_sand (0.63-2), fine_gravel (2-6.3), medium_gravel (6.3-20), coarse_gravel (20-63), cobbles (>63). "
   "Answer ONLY with a JSON object with exactly these 11 keys and numeric values.")
KEYS=['clay','fine_silt','medium_silt','coarse_silt','fine_sand','medium_sand','coarse_sand','fine_gravel','medium_gravel','coarse_gravel','cobbles']
OUT=[]; t0=time.time()
for i,p in enumerate(IMGS):
    b=os.path.basename(p); cam=camname(b); r=PP.loc[cam]; im=Image.open(p).convert('RGB'); w,h=im.size
    ppm=r.ppm*max(w,h)/max(r.width,r.height); W_mm,H_mm=w/ppm,h/ppm
    s=1400/max(w,h); im=im.resize((int(w*s),int(h*s)),Image.LANCZOS)
    msgs=[{'role':'user','content':[{'type':'image','image':im},{'type':'text','text':Q.format(w=W_mm,h=H_mm)}]}]
    text=proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    inp=proc(text=[text],images=[im],return_tensors='pt').to(model.device)
    with torch.inference_mode(): o=model.generate(**inp,max_new_tokens=220,do_sample=False)
    ans=proc.batch_decode(o[:,inp['input_ids'].shape[1]:],skip_special_tokens=True)[0]
    vals=None
    try:
        js=json.loads(ans[ans.find('{'):ans.rfind('}')+1]); vals=[float(js.get(k,0)) for k in KEYS]
    except Exception as e: pass
    OUT.append(dict(path=b,sid=sid_of(p),test='Test' in p,ans=ans,vals=vals,W_mm=W_mm,H_mm=H_mm))
    print(i,sid_of(p),vals,round(time.time()-t0),flush=True)
    if i%20==0: pickle.dump(OUT,open('/kaggle/working/vlm.pkl','wb'))
pickle.dump(OUT,open('/kaggle/working/vlm.pkl','wb')); print('done')
