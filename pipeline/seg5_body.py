
# ---------------- seg5: dense grain segmentation at native resolution (Cellpose-SAM + dense SAM-H) ----------------
import subprocess, torch, time, pickle, sys
PART = __PART__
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
