import sys, os, pickle, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep import *
from scipy import stats
SIG = [0.5 * 2 ** (i / 2) for i in range(14)]
RAD = [1, 2, 3, 5, 8, 12]
def feats(b):
    g = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    H, W = g.shape; f = []
    sd = g.std() + 1e-6; f.append(np.log(sd / (g.mean() + 1e-6)))
    bl = [g] + [cv2.GaussianBlur(g, (0, 0), s) for s in SIG]
    for k in range(len(SIG)):
        d = bl[k] - bl[k + 1]; s = d.std() + 1e-7
        f.append(np.log(s / sd)); f.append(np.log1p(max(0, stats.kurtosis(d.ravel()[::7]) + 1.5))); f.append(np.clip(stats.skew(d.ravel()[::7]), -3, 3))
    gn = (g - bl[-1]) / sd   # remove illumination trend
    for r in RAD:
        if 2 * r + 1 >= min(H, W): f += [0, 0]; continue
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        f.append(np.log(np.mean(gn - cv2.morphologyEx(gn, cv2.MORPH_OPEN, k)) + 1e-4)); f.append(np.log(np.mean(cv2.morphologyEx(gn, cv2.MORPH_CLOSE, k) - gn) + 1e-4))
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1); m = np.hypot(gx, gy)
    f.append(np.log(m.mean() / sd)); f.append(np.log(m.std() / (m.mean() + 1e-7)))
    hsv = cv2.cvtColor(b, cv2.COLOR_RGB2HSV).astype(np.float32); f.append(hsv[..., 1].mean() / 255); f.append(hsv[..., 1].std() / 255)
    return np.array(f, np.float32)
def feats_big(b, rng, C=1024, n=4):
    H, W = b.shape[:2]
    if H * W <= 1.6e6: return feats(b)
    c = min(C, H, W); out = []
    for _ in range(n):
        y = rng.integers(0, H - c + 1); x = rng.integers(0, W - c + 1); out.append(feats(b[y:y + c, x:x + c]))
    return np.mean(out, 0)
if __name__ == '__main__':
    OUT = []; t0 = time.time(); rng = np.random.default_rng(0)
    for i, p in enumerate(IMGS):
        sid = sid_of(p); test = 'Test' in p
        a0, ppm, cam, ppm0 = load_base(p)
        downs = [2.5, 1.0, 1.6, 4.0] if ppm0 > SHARP_PPM else [1.0]
        for dn in downs:
            a, ppm, cam, ppm0 = load_base(p, dn)
            for j, s in enumerate(RUNGS):
                if min(a.shape[:2]) * s < 24: break
                OUT.append(dict(sid=sid, test=test, img=os.path.basename(p), cam=cam, down=dn, ppm=ppm * s, rung=j, zoom=0, f=feats_big(rung(a, s), rng)))
        if i % 10 == 0: print(i, round(time.time() - t0), len(OUT), flush=True)
    pickle.dump(OUT, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hc.pkl'), 'wb')); print('done')
