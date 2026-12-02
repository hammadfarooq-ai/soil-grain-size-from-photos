import sys; sys.path.insert(0,'v2')
from prep import *
import pickle
rows=[]
for p in IMGS:
    a,ppm,cam,ppm0=load_base(p,4.0 if True else None)
    for tp in [1.0,2.0,4.0]:
        if ppm<tp*0.99: continue
        b=rung(a,tp/ppm); lab=cv2.cvtColor(b,cv2.COLOR_RGB2LAB).astype(np.float32)
        hp=lab-cv2.GaussianBlur(lab,(0,0),8*tp)   # remove illumination / colour cast at 8 mm scale
        L,A,B=[hp[...,i].std() for i in range(3)]
        rows.append(dict(sid=sid_of(p),test='Test' in p,cam=cam,tp=tp,L=L,A=A,B=B,chroma=np.hypot(A,B),ratio=np.hypot(A,B)/L,meanC=np.hypot(lab[...,1].mean()-128,lab[...,2].mean()-128)))
pickle.dump(rows,open('pipeline/color.pkl','wb'))
