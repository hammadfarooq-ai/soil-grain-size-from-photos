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

# ---------------- pixel-space DINOv2 features ----------------
import torch, timm, time, pickle
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; print(dev, flush=True)
net = timm.create_model('vit_large_patch14_dinov2.lvd142m', pretrained=True, num_classes=0, img_size=224).eval().to(dev)
if dev == 'cuda': net = net.half()
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
T = 224; NC = 16

def crops(b, zoom, rng):
    c = T // zoom; H, W = b.shape[:2]
    if H < c or W < c:
        ph, pw = max(0, c - H), max(0, c - W)
        b = cv2.copyMakeBorder(b, ph // 2, ph - ph // 2, pw // 2, pw - pw // 2, cv2.BORDER_REFLECT_101 if min(H, W) > 1 else cv2.BORDER_REPLICATE)
        H, W = b.shape[:2]
    n = int(min(NC, max(4, np.ceil(H * W / (c * c) * 2))))
    ys = rng.integers(0, H - c + 1, n); xs = rng.integers(0, W - c + 1, n)
    out = []
    for y, x in zip(ys, xs):
        t = b[y:y + c, x:x + c]
        t = np.rot90(t, rng.integers(0, 4))
        if rng.integers(0, 2): t = t[:, ::-1]
        t = np.ascontiguousarray(t)
        if zoom > 1: t = cv2.resize(t, (T, T), interpolation=cv2.INTER_CUBIC)
        out.append(t)
    return np.stack(out)

@torch.no_grad()
def embed(t):
    x = torch.from_numpy(((t.astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2).copy()).to(dev)
    if dev == 'cuda': x = x.half()
    outs = []
    for i in range(0, len(x), 128):
        r = net.get_intermediate_layers(x[i:i + 128], n=[11, 17, 23], return_prefix_tokens=True, norm=True)
        outs.append(torch.cat([r[2][1][:, 0], r[2][0].mean(1), r[1][0].mean(1), r[0][0].mean(1)], 1).float())
    return torch.cat(outs).mean(0).cpu().numpy().astype(np.float16)

OUT = []; t0 = time.time(); rng = np.random.default_rng(0)
for i, p in enumerate(IMGS):
    sid = sid_of(p); test = 'Test' in p
    a0, ppm, cam, ppm0 = load_base(p)
    downs = [2.5, 1.0, 1.6, 4.0] if ppm0 > SHARP_PPM else [1.0]
    for dn in downs:
        a, ppm, cam, ppm0 = load_base(p, dn)
        for j, s in enumerate(RUNGS):
            if min(a.shape[:2]) * s < 24: break
            b = rung(a, s)
            for zoom in [1, 2]:
                OUT.append(dict(sid=sid, test=test, img=os.path.basename(p), cam=cam, down=dn, ppm=ppm * s, rung=j, zoom=zoom, f=embed(crops(b, zoom, rng))))
    if i % 10 == 0: print(i, round(time.time() - t0), len(OUT), flush=True)
pickle.dump(OUT, open('/kaggle/working/px1.pkl', 'wb')); print('done', round(time.time() - t0))
