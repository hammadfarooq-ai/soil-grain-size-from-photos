"""Blind point-count mosaics on train photos (calibration of manual surface point counts vs sieve).
python pipeline/pointcount_train.py <n_per_sample> <seed> <outprefix> SID1 SID2 ..."""
import sys, glob, os, numpy as np, pandas as pd, cv2
sys.path.insert(0, 'v2')
from PIL import Image, ImageOps
from prep import IMGS, sid_of, camname, PP
n, seed, out, sids = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4:]
FIELD = 50; SHOW = 8
rng = np.random.default_rng(seed); recs = []
for s in sids:
    ps = [p for p in IMGS if 'Test' not in p and sid_of(p) == s]
    ims = []
    for p in ps:
        im = ImageOps.exif_transpose(Image.open(p)).convert('RGB'); r = PP.loc[camname(os.path.basename(p))]
        ims.append((np.asarray(im), r.ppm * max(im.size) / max(r.width, r.height)))
    k = 0
    while k < n:
        a, ppm = ims[rng.integers(len(ims))]; H, W = a.shape[:2]; half = int(FIELD / 2 * ppm)
        if min(H, W) < 2 * half + 2: half = min(H, W) // 2 - 1
        y, x = rng.integers(half, H - half), rng.integers(half, W - half)
        c = a[y - half:y + half, x - half:x + half]
        if c[half - 5:half + 5, half - 5:half + 5].mean() < 40: continue
        recs.append((s, x, y, ppm, c)); k += 1
order = rng.permutation(len(recs)); tiles = []; rows = []
for j, o in enumerate(order):
    s, x, y, ppm, c = recs[o]
    t = cv2.resize(c, (FIELD * SHOW, FIELD * SHOW), interpolation=cv2.INTER_CUBIC).copy(); m = FIELD * SHOW // 2
    for d, col in [(2, (255, 0, 0)), (6.3, (255, 200, 0)), (20, (0, 160, 255))]:
        cv2.circle(t, (m, m), int(round(d / 2 * SHOW)), col, 1, cv2.LINE_AA)
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        cv2.line(t, (m + 10 * dx, m + 10 * dy), (m + 30 * dx, m + 30 * dy), (255, 0, 0), 1)
    cv2.putText(t, str(j + 1), (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    tiles.append(t); rows.append((j + 1, s, x, y, round(ppm, 2)))
pd.DataFrame(rows, columns=['i', 'sid', 'x', 'y', 'ppm']).to_csv(out + '_pts.csv', index=False)
for j in range(0, len(tiles), 9):
    g = tiles[j:j + 9]; g += [np.zeros_like(tiles[0])] * (9 - len(g))
    Image.fromarray(np.vstack([np.hstack([np.pad(t, ((2, 2), (2, 2), (0, 0))) for t in g[r * 3:r * 3 + 3]]) for r in range(3)])).save(f'{out}_{j // 9 + 1}.jpg', quality=88)
