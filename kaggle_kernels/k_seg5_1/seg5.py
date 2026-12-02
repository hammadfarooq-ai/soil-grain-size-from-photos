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

# ---------------- seg5: dense grain segmentation at native resolution (Cellpose-SAM + dense SAM-H) ----------------
import subprocess, torch, time, pickle, sys
PART = 1
print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '', flush=True)
subprocess.run('pip install -q segment-anything cellpose', shell=True)
OUTD = '/kaggle/working/seg5'; os.makedirs(OUTD, exist_ok=True)
if PART == 0:   # test sands, every photo
    LIST = [p for p in IMGS if 'Test' in p and ('Airbus' in p or 'Kleinkummerfeld' in p)]; NREG = 3
else:           # train: full-res H374 photos + first two photos of every other sample
    LIST = [p for p in IMGS if 'Test' not in p and ('H374' in p or re.search(r'_0[12]\.', os.path.basename(p)))]; NREG = 2
print(len(LIST), 'photos', flush=True)

def to_uint16(lab): return lab.astype(np.uint16)

def save(name, **kw): np.savez_compressed(f'{OUTD}/{name}.npz', **kw)

# --- Cellpose-SAM
try:
    from cellpose import models as cpm
    CP = cpm.CellposeModel(gpu=True)
except Exception as e:
    print('cellpose load failed', e, flush=True); CP = None

def run_cp(img):
    m, fl, st = CP.eval(img, batch_size=16, flow_threshold=0.4, cellprob_threshold=0.0)
    return to_uint16(m)

# --- SAM-H dense automatic masks
ck = '/kaggle/working/sam_vit_h.pth'
subprocess.run(f'wget -q https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth -O {ck}', shell=True)
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
sam = sam_model_registry['vit_h'](checkpoint=ck).cuda().eval()
gen = SamAutomaticMaskGenerator(sam, points_per_side=64, points_per_batch=256, pred_iou_thresh=0.78, stability_score_thresh=0.86,
                                crop_n_layers=0, min_mask_region_area=0, box_nms_thresh=0.7)

def greedy(ms, order, H, W):
    lab = np.zeros((H, W), np.uint16); n = 0
    for k in order:
        seg = ms[k]['segmentation']; a = seg.sum()
        if a > 0.3 * H * W: continue
        free = seg & (lab == 0)
        if free.sum() < 0.8 * a or free.sum() < 6: continue
        n += 1; lab[free] = n
    return lab

def run_sam(img):
    with torch.inference_mode(): ms = gen.generate(img)
    H, W = img.shape[:2]
    q = sorted(range(len(ms)), key=lambda k: -(ms[k]['predicted_iou'] * ms[k]['stability_score']))
    s = sorted(range(len(ms)), key=lambda k: ms[k]['area'])      # small first
    return greedy(ms, q, H, W), greedy(ms, s, H, W)

def up(a, f): return a if f == 1 else cv2.resize(a, (a.shape[1] * f, a.shape[0] * f), interpolation=cv2.INTER_CUBIC)

t0 = time.time(); rng = np.random.default_rng(5); META = []
for i, p in enumerate(LIST):
    sid = sid_of(p); a, ppm, cam, ppm0 = load_base(p, 1.0); H, W = a.shape[:2]
    R = min(512, H, W)
    for k in range(NREG):
        y = int(rng.integers(0, H - R + 1)); x = int(rng.integers(0, W - R + 1))
        reg = np.ascontiguousarray(a[y:y + R, x:x + R]); tag = f'{PART}_{i:03d}_{k}'
        out = dict(img=reg)
        if CP is not None:
            for f in (1, 2, 4):
                try: out[f'cp{f}'] = run_cp(up(reg, f))
                except Exception as e: print('cp fail', f, e, flush=True)
        c = R // 2
        for f, S in ((4, 256), (8, 128)):
            sub = np.ascontiguousarray(reg[c - S // 2:c + S // 2, c - S // 2:c + S // 2])
            lq, ls = run_sam(up(sub, f)); out[f'samq{f}'] = lq; out[f'sams{f}'] = ls
        save(tag, **out)
        META.append(dict(tag=tag, sid=sid, img=os.path.basename(p), cam=cam, ppm=ppm, ppm0=ppm0, y=y, x=x, R=R, test='Test' in p))
        print(i, k, sid, round(time.time() - t0), flush=True)
    pickle.dump(META, open(f'{OUTD}/meta_{PART}.pkl', 'wb'))
print('done', round(time.time() - t0)); os.remove(ck)
