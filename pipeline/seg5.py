import numpy as np, pandas as pd, pickle, glob, os, cv2
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries
HERE = os.path.dirname(os.path.abspath(__file__)); OD = HERE + '/../out_seg5/seg5/'
META = pd.DataFrame(sum([pickle.load(open(f, 'rb')) for f in sorted(glob.glob(OD + 'meta_*.pkl'))], []))
UPS = {'cp1': 1, 'cp2': 2, 'cp4': 4, 'samq4': 4, 'sams4': 4, 'samq8': 8, 'sams8': 8}
_cache = {}
def grains(tag, key):
    """per grain: (area native px^2, eq diam native px, minor axis native px, border flag); plus covered fraction"""
    k = (tag, key)
    if k in _cache: return _cache[k]
    z = np.load(OD + tag + '.npz'); lab = z[key].astype(np.int32); f = UPS[key]; H, W = lab.shape; out = []
    for r in regionprops(lab):
        y0, x0, y1, x1 = r.bbox; b = y0 == 0 or x0 == 0 or y1 == H or x1 == W
        # Miles-Lantuejoul weight for interior grains (border grains dropped)
        wml = 0.0 if b else H * W / max((H - (y1 - y0)) * (W - (x1 - x0)), 1)
        out.append((r.area / f**2, np.sqrt(4 * r.area / np.pi) / f, r.minor_axis_length / f, b, wml))
    g = np.array(out).reshape(-1, 5); res = (g, (lab > 0).mean(), H * W / f**2); _cache[k] = res; return res

def overlay(tag, key, path, crop=None):
    z = np.load(OD + tag + '.npz'); img = z['img']; lab = z[key]; f = UPS[key]
    if key.startswith('sam'):
        R = img.shape[0]; S = lab.shape[0] // f; c = R // 2; img = img[c - S // 2:c + S // 2, c - S // 2:c + S // 2]
    up = cv2.resize(img, (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_CUBIC)
    bd = find_boundaries(lab, mode='inner'); o = up.copy(); o[bd] = (255, 0, 0); o[lab == 0] = (o[lab == 0] * 0.6 + np.array([0, 0, 90])).astype(np.uint8)
    if crop: o = o[:crop, :crop]; up = up[:crop, :crop]
    cv2.imwrite(path, cv2.cvtColor(np.concatenate([up, o], 1), cv2.COLOR_RGB2BGR))

LBIN = np.arange(-4.5, 3.01, 0.25)   # log2 mm
def dens(sid, key, size=1, lo=3.0, drop_border=False):
    """area-weighted size density (fraction of segmented area per log2-mm bin) pooled over the sample's regions,
    using grains with size >= lo native px; also returns coverage"""
    rows = META[META.sid == sid]; h = np.zeros(len(LBIN) - 1); tot = 0; cov = []
    for r in rows.itertuples():
        g, c, A = grains(r.tag, key); cov.append(c)
        if drop_border: g = g[g[:, 3] == 0]
        sz = g[:, size] / r.ppm; w = g[:, 0]
        hh, _ = np.histogram(np.log2(np.maximum(sz, 1e-6)), LBIN, weights=w); h += hh; tot += A
    return h / tot, float(np.mean(cov))
