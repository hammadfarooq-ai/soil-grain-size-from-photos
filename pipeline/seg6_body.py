
# ---------------- seg6: SAM detection-efficiency calibration by downscaling coarse sands ----------------
import subprocess, torch, time, pickle, sys
PART = __PART__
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
