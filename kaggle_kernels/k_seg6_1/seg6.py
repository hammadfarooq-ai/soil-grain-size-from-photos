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

# ---------------- seg6: SAM detection-efficiency calibration by downscaling coarse sands ----------------
import subprocess, torch, time, pickle, sys
PART = 1
print('cuda', torch.cuda.is_available(), flush=True)
subprocess.run('pip install -q segment-anything', shell=True)
OUTD = '/kaggle/working/seg6'; os.makedirs(OUTD, exist_ok=True)
CAL = ['Kleinkummerfeld 2-3', 'Kleinkummerfeld 2-2', 'Kleinkummerfeld 9-4', 'Airbus BS6-3', 'Airbus BS10-4bis7', 'Airbus BS12-5bis8']
LIST = [p for p in IMGS if 'Test' in p and any(c in p for c in CAL)]
LIST = [p for i, p in enumerate(LIST) if i % 2 == PART]
print(len(LIST), 'photos', flush=True)
ck = '/kaggle/working/sam_vit_h.pth'
subprocess.run(f'wget -q https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth -O {ck}', shell=True)
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
sam = sam_model_registry['vit_h'](checkpoint=ck).cuda().eval()
gen = SamAutomaticMaskGenerator(sam, points_per_side=64, points_per_batch=256, pred_iou_thresh=0.78, stability_score_thresh=0.86,
                                crop_n_layers=0, min_mask_region_area=0, box_nms_thresh=0.7)
def run_sam(img):
    with torch.inference_mode(): ms = gen.generate(img)
    H, W = img.shape[:2]; lab = np.zeros((H, W), np.uint16); n = 0
    for k in sorted(range(len(ms)), key=lambda k: -(ms[k]['predicted_iou'] * ms[k]['stability_score'])):
        seg = ms[k]['segmentation']; a = seg.sum()
        if a > 0.3 * H * W: continue
        free = seg & (lab == 0)
        if free.sum() < 0.8 * a or free.sum() < 6: continue
        n += 1; lab[free] = n
    return lab
def up(a, f): return cv2.resize(a, (a.shape[1] * f, a.shape[0] * f), interpolation=cv2.INTER_CUBIC)
def down(a, s): return a if s == 1 else cv2.resize(a, (round(a.shape[1] / s), round(a.shape[0] / s)), interpolation=cv2.INTER_AREA)
def grid(L, T):
    n = int(np.ceil(L / T)); return [0] if n == 1 else [round(i * (L - T) / (n - 1)) for i in range(n)]
t0 = time.time(); rng = np.random.default_rng(11 + PART); META = []
for i, p in enumerate(LIST):
    sid = sid_of(p); a, ppm, cam, ppm0 = load_base(p, 1.0); H, W = a.shape[:2]
    for k in range(1):
        R = 768; y = int(rng.integers(0, H - R + 1)); x = int(rng.integers(0, W - R + 1)); reg = np.ascontiguousarray(a[y:y + R, x:x + R])
        out = dict(img=reg)
        for s in (1, 2, 3):
            for f, T, sub in ((4, 256, 768), (8, 128, 384)):
                c0 = (R - sub) // 2; b = down(reg[c0:c0 + sub, c0:c0 + sub], s); L = b.shape[0]; T_ = min(T, L)
                labs = []
                for yy in grid(L, T_):
                    for xx in grid(L, T_):
                        labs.append((yy, xx, run_sam(up(np.ascontiguousarray(b[yy:yy + T_, xx:xx + T_]), f))))
                out[f's{s}f{f}'] = np.stack([l for _, _, l in labs]); out[f's{s}f{f}_pos'] = np.array([(yy, xx) for yy, xx, _ in labs])
                print(i, k, s, f, len(labs), round(time.time() - t0), flush=True)
        tag = f'{PART}_{i:03d}_{k}'; np.savez_compressed(f'{OUTD}/{tag}.npz', **out)
        META.append(dict(tag=tag, sid=sid, img=os.path.basename(p), ppm=ppm, y=y, x=x))
        pickle.dump(META, open(f'{OUTD}/meta_{PART}.pkl', 'wb'))
print('done', round(time.time() - t0)); os.remove(ck)
