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
