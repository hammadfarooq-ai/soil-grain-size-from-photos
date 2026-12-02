import numpy as np, pandas as pd, os, glob, re, unicodedata, cv2, io
from PIL import Image, ImageOps

def find_root():
    c = glob.glob('/kaggle/input/**/Training_labels_updated.csv', recursive=True)
    if c: return os.path.dirname(c[0]) + '/'
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'raw') + '/'

D = find_root()
SS = pd.read_csv(D + 'sample_submission.csv')
PP = pd.read_csv(D + 'ppm_updated.csv').set_index('phone')
IMGS = sorted(p.replace('\\', '/') for p in glob.glob(D + '**/*.*', recursive=True) if p.lower().endswith(('.jpg', '.jpeg', '.png')))

def norm(s):
    s = unicodedata.normalize('NFC', s).replace('ü', 'ue')
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9]', '', s.lower())

def camname(b):
    f = norm(b)
    if f.startswith('iphone14'): return 'iPhone 14'
    if f.startswith('iphone16'): return 'iPhone 16'
    if 'fusion' in f: return 'Motorola Edge 60 Fusion'
    if 'motorola' in f: return 'Motorola Edge'
    return 'Samsung A52'

def sid_of(p):
    b = os.path.basename(p)
    if 'Test' in p:
        s = norm(re.sub(r'\s*\(\d+\)', '', os.path.splitext(b)[0]))
        c = [t for t in SS.sample_id if norm(t) in s]
        return max(c, key=len)
    return re.search(r'_([A-Z]\d{3})_\d+\.', b).group(1)

_QT = None
def qtables():
    global _QT
    if _QT is None:
        p = [x for x in IMGS if 'Motorola_Edge_H030_01' in x][0]
        _QT = Image.open(p).quantization
    return _QT

SHARP_PPM = 6.0     # photos above this are full-resolution originals
BASE_DOWN = 2.5     # the Motorola training photos were downscaled 2.5x from native

def trainlike(a, f):
    """uint8 RGB -> area-downscale by f and re-encode with the training JPEG tables (4:2:0)."""
    h, w = a.shape[:2]
    b = cv2.resize(a, (round(w / f), round(h / f)), interpolation=cv2.INTER_AREA)
    buf = io.BytesIO(); Image.fromarray(b).save(buf, format='JPEG', qtables=qtables(), subsampling=2)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert('RGB'))

def trim(a, ppm):
    """cut dark tray borders, 3 mm safety margin"""
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32); H, W = g.shape
    rm = g.mean(1); cm = g.mean(0); thr = 0.55 * np.median(g)
    r0 = 0
    while r0 < H * 0.3 and rm[r0] < thr: r0 += 1
    r1 = H
    while r1 > H * 0.7 and rm[r1 - 1] < thr: r1 -= 1
    c0 = 0
    while c0 < W * 0.3 and cm[c0] < thr: c0 += 1
    c1 = W
    while c1 > W * 0.7 and cm[c1 - 1] < thr: c1 -= 1
    m = int(round(3 * ppm))
    return a[r0 + m:r1 - m, c0 + m:c1 - m]

def load_base(p, down=None):
    """returns (uint8 RGB base image, ppm of base, camera, native ppm).
    Full-res photos are brought through the same degradation as the training photos (downscale `down`, JPEG)."""
    cam = camname(os.path.basename(p))
    im = ImageOps.exif_transpose(Image.open(p)).convert('RGB'); w, h = im.size
    r = PP.loc[cam]; ppm0 = r.ppm * max(w, h) / max(r.width, r.height)
    a = np.asarray(im); ppm = ppm0
    if ppm0 > SHARP_PPM:
        f = BASE_DOWN if down is None else down
        if f > 1.001:
            a = trainlike(a, f); ppm = ppm0 / f
    a = trim(a, ppm)
    return a, ppm, cam, ppm0

def rung(a, s):
    """area-downscale base by factor s<=1"""
    if s > 0.999: return a
    h, w = a.shape[:2]
    return cv2.resize(a, (max(8, round(w * s)), max(8, round(h * s))), interpolation=cv2.INTER_AREA)

RUNGS = [2.0 ** (-j / 2) for j in range(0, 11)]   # 1 .. 1/32

# ---------------- SAM grain masks, fine tiles + per-mask appearance stats ----------------
import subprocess, torch, time, pickle, sys
PART = 1; NPART = 2
print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '', flush=True)
subprocess.run('pip install -q segment-anything', shell=True)
ck = '/kaggle/working/sam_vit_h.pth'
subprocess.run(f'wget -q https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth -O {ck}', shell=True)
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
sam = sam_model_registry['vit_h'](checkpoint=ck).cuda().eval()
gen = SamAutomaticMaskGenerator(sam, points_per_side=48, points_per_batch=192, pred_iou_thresh=0.80, stability_score_thresh=0.88, crop_n_layers=0, min_mask_region_area=0, box_nms_thresh=0.7)

def props(m, lab, bbox):
    ys, xs = np.nonzero(m); a = len(ys)
    if a < 12: return None
    c = np.cov(np.vstack([xs, ys])); ev = np.sort(np.linalg.eigvalsh(c))[::-1]
    H, W = m.shape; border = (ys.min() == 0) or (xs.min() == 0) or (ys.max() == H - 1) or (xs.max() == W - 1)
    mino = 4 * np.sqrt(max(ev[1], 1e-6)); r = int(max(2, 0.15 * mino))
    x0, y0, x1, y1 = max(0, xs.min() - r), max(0, ys.min() - r), min(W, xs.max() + r + 1), min(H, ys.max() + r + 1)
    sub = m[y0:y1, x0:x1].astype(np.uint8); L = lab[y0:y1, x0:x1]
    ring = cv2.dilate(sub, np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool) & ~sub.astype(bool)
    core = cv2.erode(sub, np.ones((3, 3), np.uint8)).astype(bool)
    if core.sum() < 6: core = sub.astype(bool)
    ins = L[core]; out = L[ring] if ring.sum() > 3 else ins
    hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)); solid = a / max(cv2.contourArea(hull), 1.0)
    return (a, mino, 4 * np.sqrt(max(ev[0], 1e-6)), float(border), ins[:, 0].mean(), ins[:, 0].std(), out[:, 0].mean(), out[:, 0].std(),
            ins[:, 1].mean(), ins[:, 2].mean(), out[:, 1].mean(), out[:, 2].mean(), min(solid, 1.5))

def greedy(ms, order, H, W, lab):
    occ = np.zeros((H, W), bool); out = []
    for k in order:
        seg = ms[k]['segmentation']; a = seg.sum()
        if a > 0.3 * H * W or (seg & occ).sum() > 0.2 * a: continue
        seg = seg & ~occ; pr = props(seg, lab, None)
        if pr is None: continue
        occ |= seg; out.append(pr + (float(ms[k]['predicted_iou']), float(ms[k]['stability_score'])))
    return np.array(out, np.float32).reshape(-1, 15), float(occ.mean())

def run(tile):
    h, w = tile.shape[:2]; f = 1024 / max(h, w)
    up = cv2.resize(tile, (round(w * f), round(h * f)), interpolation=cv2.INTER_CUBIC)
    with torch.inference_mode(): ms = gen.generate(up)
    H, W = up.shape[:2]; lab = cv2.cvtColor(up, cv2.COLOR_RGB2LAB).astype(np.float32)
    big = sorted(range(len(ms)), key=lambda k: -ms[k]['area'])
    q = sorted(range(len(ms)), key=lambda k: -(ms[k]['predicted_iou'] * ms[k]['stability_score']))
    gb, cb = greedy(ms, big, H, W, lab); gq, cq = greedy(ms, q, H, W, lab)
    return dict(f=f, H=H, W=W, gb=gb, cb=cb, gq=gq, cq=cq, Lmean=float(lab[..., 0].mean()), Lstd=float(lab[..., 0].std()))

OUT = []; t0 = time.time(); rng = np.random.default_rng(1)
for i, p in enumerate(IMGS):
    if i % NPART != PART: continue
    sid = sid_of(p); test = 'Test' in p
    a, ppm, cam, ppm0 = load_base(p, 1.0)
    sharp = ppm0 > SHARP_PPM
    jobs = [('fine', 0, 192, 6), ('clod', 2, 384, 3), ('clod', 1, 384, 2)] if sharp else [('fine', 0, 192, 2), ('clod', 0, 384, 2)]
    for mode, j, TS, nt in jobs:
        b = rung(a, 0.5 ** j); H, W = b.shape[:2]; c = (min(TS, H), min(TS, W))
        for t in range(nt):
            y = rng.integers(0, H - c[0] + 1); x = rng.integers(0, W - c[1] + 1)
            r = run(np.ascontiguousarray(b[y:y + c[0], x:x + c[1]]))
            r.update(sid=sid, test=test, img=os.path.basename(p), cam=cam, ppm=ppm * 0.5 ** j, rung=j, mode=mode); OUT.append(r)
    print(i, sid, round(time.time() - t0), len(OUT), flush=True)
    if i % 20 < NPART: pickle.dump(OUT, open(f'/kaggle/working/sam4_{PART}.pkl', 'wb'))
pickle.dump(OUT, open(f'/kaggle/working/sam4_{PART}.pkl', 'wb')); print('done', round(time.time() - t0))
os.remove(ck)
