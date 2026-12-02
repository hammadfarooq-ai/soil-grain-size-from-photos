
# ---------------- SAM grain masks on a pixel-space pyramid ----------------
import subprocess, torch, time, pickle, sys
PART = __PART__; NPART = 2
print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '', flush=True)
subprocess.run('pip install -q segment-anything', shell=True)
ck = '/kaggle/working/sam_vit_h.pth'
subprocess.run(f'wget -q https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth -O {ck}', shell=True)
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
sam = sam_model_registry['vit_h'](checkpoint=ck).cuda().eval()
gen = SamAutomaticMaskGenerator(sam, points_per_side=48, points_per_batch=192, pred_iou_thresh=0.80, stability_score_thresh=0.88, crop_n_layers=0, min_mask_region_area=0, box_nms_thresh=0.7)
TS = 384

def props(m):
    ys, xs = np.nonzero(m); a = len(ys)
    if a < 12: return None
    c = np.cov(np.vstack([xs, ys])); ev = np.sort(np.linalg.eigvalsh(c))[::-1]
    H, W = m.shape; border = (ys.min() == 0) or (xs.min() == 0) or (ys.max() == H - 1) or (xs.max() == W - 1)
    return a, 4 * np.sqrt(max(ev[1], 1e-6)), 4 * np.sqrt(max(ev[0], 1e-6)), float(border)

def greedy(ms, order, H, W):
    occ = np.zeros((H, W), bool); out = []
    for k in order:
        seg = ms[k]['segmentation']; a = seg.sum()
        if a > 0.3 * H * W or (seg & occ).sum() > 0.2 * a: continue
        seg = seg & ~occ; pr = props(seg)
        if pr is None: continue
        occ |= seg; out.append(pr + (float(ms[k]['predicted_iou']), float(ms[k]['stability_score'])))
    return np.array(out, np.float32).reshape(-1, 6), float(occ.mean())

def run(tile):
    h, w = tile.shape[:2]; f = 1024 / max(h, w)
    up = cv2.resize(tile, (round(w * f), round(h * f)), interpolation=cv2.INTER_CUBIC)
    with torch.inference_mode(): ms = gen.generate(up)
    H, W = up.shape[:2]
    q = sorted(range(len(ms)), key=lambda k: -(ms[k]['predicted_iou'] * ms[k]['stability_score']))
    big = sorted(range(len(ms)), key=lambda k: -ms[k]['area'])
    gq, cq = greedy(ms, q, H, W); gb, cb = greedy(ms, big, H, W)
    return dict(f=f, H=H, W=W, gq=gq, cq=cq, gb=gb, cb=cb)

OUT = []; t0 = time.time(); rng = np.random.default_rng(0)
for i, p in enumerate(IMGS):
    if i % NPART != PART: continue
    sid = sid_of(p); test = 'Test' in p
    a, ppm, cam, ppm0 = load_base(p, 1.0)        # native pixels (SAM is a measuring device here, no train-like degradation)
    sharp = ppm0 > SHARP_PPM
    ntile = [4, 4, 3, 2, 1, 1] if sharp else [4, 2, 1, 1]
    for j, nt in enumerate(ntile):
        b = rung(a, 0.5 ** j); H, W = b.shape[:2]
        if min(H, W) < 40: break
        c = (min(TS, H), min(TS, W)); nt = int(min(nt, np.ceil(H * W / (c[0] * c[1]))))
        for t in range(nt):
            y = rng.integers(0, H - c[0] + 1); x = rng.integers(0, W - c[1] + 1)
            r = run(np.ascontiguousarray(b[y:y + c[0], x:x + c[1]]))
            r.update(sid=sid, test=test, img=os.path.basename(p), cam=cam, ppm=ppm * 0.5 ** j, rung=j); OUT.append(r)
    print(i, sid, round(time.time() - t0), len(OUT), flush=True)
    if i % 20 < NPART: pickle.dump(OUT, open(f'/kaggle/working/sam3_{PART}.pkl', 'wb'))
pickle.dump(OUT, open(f'/kaggle/working/sam3_{PART}.pkl', 'wb')); print('done', round(time.time() - t0))
os.remove(ck)
