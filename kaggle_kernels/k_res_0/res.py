import os,re,glob,sys,time,numpy as np,pandas as pd,cv2
from PIL import Image,ImageOps
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from skimage.morphology import h_maxima
from skimage.measure import regionprops
from multiprocessing import Pool
SUPPORT=np.array([0.002,0.0063,0.02,0.063,0.2,0.63,2,6.3,20,63,200])
PPM_COMMON = 4.5
PPM_NATIVE = {"Motorola_Edge": (11.492, 4000), "Samsung_A52": (26.33, 9248), "Motorola_Edge_60_fusion": (12.465, 4096),
              "iPhone14": (13.942, 4032), "iPhone_16": (19.525, 5712), "iPhone16": (19.525, 5712)}

def camera_and_id(fname, split):
    base = os.path.splitext(os.path.basename(fname))[0]
    if split == "train":
        m = re.match(r"(Motorola_Edge_60_fusion|Motorola_Edge|Samsung_A52)_([A-Z]\d{3})_(\d+)", base)
        return m.group(1), m.group(2), int(m.group(3))
    m = re.match(r"(iPhone_16|iPhone16|iPhone14)_HPC_(.+?)(?: \((\d+)\))?$", base)
    return m.group(1), "HPC_" + m.group(2).replace("Münster", "Muenster").replace(",", "_"), int(m.group(3) or 0)

def crop_tray(img, occ=0.45):
    H, W_ = img.shape[:2]; s = 400 / max(H, W_)
    small = cv2.GaussianBlur(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (0, 0), 3)
    labc = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32); h, w = labc.shape[:2]
    center = labc[int(.3*h):int(.7*h), int(.3*w):int(.7*w)].reshape(-1, 3); med = np.median(center, 0)
    d = np.linalg.norm(labc - med, axis=2)
    thr = max(np.percentile(np.linalg.norm(center - med, axis=1), 95) * 1.6, 12)
    soil = (d < thr) & (labc[..., 0] > 0.5 * med[0])
    rows, cols = soil.mean(1), soil.mean(0)
    def expand(v, c):
        a = b = c
        while a > 0 and v[a-1] > occ: a -= 1
        while b < len(v)-1 and v[b+1] > occ: b += 1
        return a, b
    y0, y1 = expand(rows, h//2); x0, x1 = expand(cols, w//2)
    y0, y1, x0, x1 = int(y0/s), int((y1+1)/s), int(x0/s), int((x1+1)/s)
    hh, ww = y1-y0, x1-x0
    return img[y0+int(.03*hh):y1-int(.03*hh), x0+int(.03*ww):x1-int(.03*ww)]

def load_crop(path, cam, target_ppm=None):
    im = np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
    ppm_nat, w_nat = PPM_NATIVE[cam]; ppm_eff = ppm_nat * max(im.shape[:2]) / w_nat
    crop = crop_tray(im)
    if target_ppm is None: return crop, ppm_eff
    s = target_ppm / ppm_eff
    return cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC), target_ppm


LEVELS = np.array([2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 98]); LOGD = np.log10(SUPPORT); LO, HI = np.log10(0.0005), np.log10(200)

def segment_grains(img, ppm, dmin_mm, contrast_thr=0.06, solidity_thr=0.6):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32); gn = g / (cv2.GaussianBlur(g, (0, 0), 20 * ppm / 4) + 1e-3)
    gs = cv2.GaussianBlur(gn, (0, 0), max(0.3 * dmin_mm * ppm / 2, 0.6)); loc = cv2.GaussianBlur(gs, (0, 0), 2 * dmin_mm * ppm)
    rmin = max(dmin_mm * ppm / 2, 1.0); bright = ndi.binary_opening(gs > loc, iterations=max(1, int(rmin / 2)))
    dist = ndi.distance_transform_edt(bright); markers, n = ndi.label(h_maxima(dist, max(0.5 * rmin, 0.5)) & (dist >= rmin))
    if n == 0: return None
    labk = watershed(-dist, markers, mask=bright); ids = np.arange(1, n + 1)
    dil = ndi.grey_dilation(labk, size=5); outer = (labk == 0) & (dil > 0)
    contrast = ndi.mean(gs, labk, ids) - np.nan_to_num(ndi.mean(np.where(outer, gs, np.nan), dil, ids), nan=1.0)
    keep = np.zeros(n + 1, bool)
    for rp in regionprops(labk):
        if rp.solidity >= solidity_thr and contrast[rp.label - 1] >= contrast_thr and 2 * np.sqrt(rp.area / np.pi) / ppm >= dmin_mm: keep[rp.label] = True
    return np.where(keep[labk], labk, 0)

def hf_energy(img, ppm, scale_mm):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32); gn = g / (cv2.GaussianBlur(g, (0, 0), 20 * ppm / 4) + 1e-3)
    hf = gn - cv2.GaussianBlur(gn, (0, 0), max(scale_mm * ppm / 4, 0.6)); return cv2.GaussianBlur(hf * hf, (0, 0), max(scale_mm * ppm / 2, 1.0)) ** 0.5

def segment_multiscale(img, ppm, scales_mm=(8, 2.5, 0.8, 0.25), hf_ratio=0.6):
    H, W_ = img.shape[:2]; free = np.ones((H, W_), bool); grains = []; accepted = np.zeros((H, W_), np.int32); nid = 0
    for si, dmin in enumerate(scales_mm):
        coarse = dmin >= 0.8
        labk = segment_grains(img, ppm, dmin, contrast_thr=0.10 if coarse else 0.05, solidity_thr=0.82 if coarse else 0.6)
        if labk is None: continue
        hf = hf_energy(img, ppm, dmin / 4); ids = np.unique(labk); ids = ids[ids > 0]
        if len(ids) == 0: continue
        area_all = ndi.sum(np.ones_like(labk), labk, ids); area_free = ndi.sum(free.astype(np.uint8), labk, ids); hf_in = ndi.mean(hf, labk, ids)
        dil = ndi.grey_dilation(labk, size=int(max(3, 0.5 * dmin * ppm)) | 1); ring = (labk == 0) & (dil > 0)
        hf_out = np.nan_to_num(ndi.mean(np.where(ring, hf, np.nan), dil, ids), nan=np.inf)
        dmax = scales_mm[si - 1] * 2.5 if si else 1e9
        for k, i in enumerate(ids):
            if area_free[k] < 0.8 * area_all[k]: continue
            d = 2 * np.sqrt(area_all[k] / np.pi) / ppm
            if d < dmin or d > dmax: continue
            if si < len(scales_mm) - 1 and hf_in[k] > hf_ratio * hf_out[k]: continue
            m = labk == i; nid += 1; accepted[m] = nid; grains.append((d, area_all[k])); free &= ~ndi.binary_dilation(m, iterations=2)
    grains = np.array(grains).reshape(-1, 2); gfin = scales_mm[-1]; hf = hf_energy(img, ppm, gfin)
    near = ndi.binary_dilation(accepted > 0, iterations=int(max(2, 1.5 * gfin * ppm)))
    smooth = hf < np.percentile(hf[accepted > 0], 30) if (accepted > 0).any() else np.ones_like(free)
    return grains, (free & ~near & smooth).mean()

def cumulative_ms(grains, matrix_frac, dmin_mm, shape_factor=0.9):
    d = grains[:, 0] * shape_factor; a = grains[:, 1]; tot = a.sum(); cum = np.full(len(SUPPORT), np.nan)
    for k, s in enumerate(SUPPORT):
        if s >= dmin_mm: cum[k] = 100 * (matrix_frac + (1 - matrix_frac) * (a[d < s].sum() / tot if tot > 0 else 1.0))
    cum[-1] = 100; return cum


import glob as _g
D=os.path.dirname(_g.glob('/kaggle/input/**/iPhone14_HPC_Audorfring (1).JPG',recursive=True)[0])+'/'
OUT='/kaggle/working/stereo_res.csv'
SANDS=['Airbus BS10-4bis7','Airbus BS12-5bis8','Airbus BS6-3','Kleinkummerfeld 18-3','Kleinkummerfeld 2-2','Kleinkummerfeld 2-3','Kleinkummerfeld 9-4']
def run(a):
    f,sid,ppm=a
    cam,_,_=camera_and_id(f,'test')
    img,p=load_crop(f,cam,ppm); H,W_=img.shape[:2]; T=int(50*p); rows=[]
    ys=np.linspace(0,max(H-T,0),3).astype(int); xs=np.linspace(0,max(W_-T,0),3).astype(int)
    for ti,(y,x) in enumerate([(ys[1],xs[1]),(ys[0],xs[0]),(ys[2],xs[2])]):
        gr,mf=segment_multiscale(img[y:y+T,x:x+T],p,(8,2.5,0.8,0.25)); cum=cumulative_ms(gr,mf,0.25)
        rows.append(dict(sid=sid,file=os.path.basename(f),ppm=ppm,tile=ti,n=len(gr),matrix=mf,**{f"st_{s}":c for s,c in zip(SUPPORT,cum)}))
    return rows
if __name__=='__main__':
    files=sorted(glob.glob(D+'*.JPG'))
    jobs=[]
    for s in SANDS:
        fs=[f for f in files if s.replace(' ','') in f.replace(' ','').replace('_','') or s in f]
        fs=[f for f in files if re.search(re.escape(s),f)][:2]
        for f in fs:
            for ppm in (6,9,13,19.5): jobs.append((f,s,ppm))
    print(len(jobs),'jobs',flush=True); t=time.time()
    out=[]
    with Pool(os.cpu_count() or 4) as p:
        for r in p.imap_unordered(run,jobs): out+=r; print(len(out),round(time.time()-t),flush=True); pd.DataFrame(out).to_csv(OUT,index=False)
