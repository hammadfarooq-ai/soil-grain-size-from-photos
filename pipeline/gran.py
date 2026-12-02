import sys; sys.path.insert(0,'v2')
from prep import *
from skimage.morphology import disk, opening
def ps(g, rs):
    g=g.astype(np.float32); base=g-g.min(); prev=g; v=[]
    for r in rs:
        o=cv2.morphologyEx(g, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)))
        v.append((prev-o).sum()); prev=o
    v=np.array(v); return v/v.sum()
if __name__=='__main__':
    rng=np.random.default_rng(0); rs=list(range(1,16))
    for p in IMGS:
        if 'Test' not in p or not ('Airbus' in p or 'Kleinkummerfeld' in p): continue
        a,ppm,cam,ppm0=load_base(p,1.0); g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY); H,W=g.shape
        acc=0
        for k in range(4):
            y=rng.integers(0,H-1024); x=rng.integers(0,W-1024); acc=acc+ps(g[y:y+1024,x:x+1024],rs)
        acc/=4; cum=1-np.cumsum(acc)  # fraction of 'volume' in structures wider than 2r+1
        print(sid_of(p)[4:].ljust(22), ' '.join(f'{100*c:3.0f}' for c in cum[[1,3,5,7,9,13]]), ' widths px', [2*r+1 for r in [2,4,6,8,10,14]], flush=True)
