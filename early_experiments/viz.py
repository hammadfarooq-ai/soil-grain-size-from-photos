import matplotlib.pyplot as plt, re, unicodedata
from PIL import Image
P=pd.read_csv(D+'ppm_updated.csv')
def cam(fn):
    f=fn.lower().replace('_',' ')
    if 'iphone14' in f.replace(' ','') : return 'iPhone 14'
    if 'iphone16' in f.replace(' ','') : return 'iPhone 16'
    if 'fusion' in f: return 'Motorola Edge 60 Fusion'
    if 'motorola' in f: return 'Motorola Edge'
    if 'samsung' in f: return 'Samsung A52'
IM=[(p,os.path.basename(p)) for p in J]
fig,ax=plt.subplots(4,8,figsize=(24,12))
tr_ids=tr.sample_id.tolist()
sel=[]
for sid in tr_ids[:24]:
    m=[p for p,b in IM if re.search('_'+sid+r'_\d',b)]
    if m: sel.append((m[0],sid+' f<.063=%.0f f<2=%.0f'%(tr.set_index('sample_id').loc[sid,'0.063'],tr.set_index('sample_id').loc[sid,'2'])))
tes=[(p,b[:28]) for p,b in IM if 'Test' in p]
tes=[t for i,t in enumerate(tes) if i%4==0][:8]
for a,(p,t) in zip(ax.flat,sel+tes):
    im=Image.open(p); im.thumbnail((400,400)); a.imshow(im); a.set_title(t+' %s'%(Image.open(p).size,),fontsize=8); a.axis('off')
plt.tight_layout(); plt.show()
