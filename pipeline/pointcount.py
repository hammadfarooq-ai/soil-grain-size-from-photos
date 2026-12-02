"""Point-count mosaics for manual sieve-class labelling of test photos.
python pipeline/pointcount.py <name-substring> <n_points> <seed> <outprefix>
Each tile: 50 mm field around a random point (native res, shown at 8 px/mm), crosshair,
circles of diameter 2 / 6.3 / 20 mm centred on the point. Points listed in <outprefix>_pts.csv."""
import sys, glob, numpy as np, pandas as pd, cv2
from PIL import Image, ImageOps
sub, n, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
PPM = 13.942; FIELD = 50; SHOW = 8   # mm, display px/mm
ps = sorted(p for p in glob.glob('data/raw/Test_All_Photos/Test_All_Photos/*') if sub in p)
ims = [np.asarray(ImageOps.exif_transpose(Image.open(p)).convert('RGB')) for p in ps]
rng = np.random.default_rng(seed); pts = []; tiles = []
half = int(FIELD / 2 * PPM)
while len(pts) < n:
    k = rng.integers(len(ims)); a = ims[k]; H, W = a.shape[:2]
    y, x = rng.integers(half, H - half), rng.integers(half, W - half)
    c = a[y - half:y + half, x - half:x + half]
    if c[half - 20:half + 20, half - 20:half + 20].mean() < 70: continue   # tray wall / shadow-free check
    t = cv2.resize(c, (FIELD * SHOW, FIELD * SHOW), interpolation=cv2.INTER_AREA).copy(); m = FIELD * SHOW // 2
    for d, col in [(2, (255, 0, 0)), (6.3, (255, 200, 0)), (20, (0, 160, 255))]:
        cv2.circle(t, (m, m), int(round(d / 2 * SHOW)), col, 1, cv2.LINE_AA)
    cv2.line(t, (m - 30, m), (m - 10, m), (255, 0, 0), 1); cv2.line(t, (m + 10, m), (m + 30, m), (255, 0, 0), 1)
    cv2.line(t, (m, m - 30), (m, m - 10), (255, 0, 0), 1); cv2.line(t, (m, m + 10), (m, m + 30), (255, 0, 0), 1)
    cv2.putText(t, str(len(pts) + 1), (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    pts.append((len(pts) + 1, ps[k].split('(')[-1][0], x, y)); tiles.append(t)
pd.DataFrame(pts, columns=['i', 'photo', 'x', 'y']).to_csv(out + '_pts.csv', index=False)
for j in range(0, n, 9):
    g = tiles[j:j + 9]; g += [np.zeros_like(tiles[0])] * (9 - len(g))
    rows = [np.hstack([np.pad(t, ((2, 2), (2, 2), (0, 0))) for t in g[r * 3:r * 3 + 3]]) for r in range(3)]
    Image.fromarray(np.vstack(rows)).save(f'{out}_{j // 9 + 1}.jpg', quality=88)
