import sys,glob,os,re,unicodedata
from PIL import Image,ImageOps
R=sys.argv[1]; out=sys.argv[2]
fs=sorted(glob.glob(R+'/Test_All_Photos/**/*.JPG',recursive=True))
seen={}
for f in fs:
    k=re.sub(r' \(\d+\)\.JPG|\.JPG','',os.path.basename(f)); seen.setdefault(k,[]).append(f)
for k,v in seen.items():
    im=ImageOps.exif_transpose(Image.open(v[0])).convert('RGB'); w,h=im.size
    nm=re.sub(r'[^A-Za-z0-9]','',unicodedata.normalize('NFKD',k))
    im.resize((1000,int(1000*h/w))).save(f'{out}/{nm}_full.jpg',quality=85)
    c=800; im.crop((w//2-c//2,h//2-c//2,w//2+c//2,h//2+c//2)).save(f'{out}/{nm}_native.jpg',quality=92)
    print(k,len(v),im.size)
