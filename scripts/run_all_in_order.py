# Auto-extracted from notebooks/DFA16_master_notebook.ipynb, cells in original order.
# Run inside Jupyter, or as one script (display() is shimmed below).
try:
    display
except NameError:
    display = print


# ======== 01_config_paths_cache_paper_values ========
import os, sys, io, re, json, glob, time, copy, shutil, random, platform, contextlib, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF
import matplotlib.pyplot as plt
import pandas as pd
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- EDIT THESE PATHS
ROOT        = Path(r"D:\DUO_Experiment")
DUO_DIR     = ROOT / "duo_yolo"                    # images/{train,val,test} and labels/{train,val,test} (YOLO format, 4 classes)
DATA_YAML   = DUO_DIR / "data.yaml"                # the data file used to train the detectors
SUWN_DIR    = ROOT / "Shallow-UWnet"               # folder with model.py and snapshots/model.ckpt
ADAPTER_DIR = ROOT / "adapters"                    # adapter files named feat_h16_s{seed}_lam{lam}.pt
DET = {                                            # raw-trained detectors (trained once, then frozen)
    "YOLOv8n": ROOT / "detectors" / "yolov8n_raw.pt",
    "YOLO11s": ROOT / "detectors" / "yolo11s_raw.pt",
    "YOLO11n": ROOT / "detectors" / "yolo11n_raw.pt",
    "YOLO26n": ROOT / "detectors" / "yolo26n_raw.pt",
}
DET_RECIPE  = {"YOLOv8n": dict(epochs=50, batch=16, start="yolov8n.pt"),    # used only if a detector file is missing
               "YOLO11s": dict(epochs=20, batch=4, start="yolo11s.pt"),
               "YOLO11n": dict(epochs=20, batch=4, start="yolo11n.pt"),
               "YOLO26n": dict(epochs=20, batch=4, start="yolo26n.pt")}
RUOD4_DIR   = ROOT / "ruod4"                       # filtered RUOD-4: images/{train,val,test}, labels/... (test = the 336 images)
DET_RUOD4   = ROOT / "detectors" / "yolov8n_ruod4.pt"
ROS_LOGS    = {5: Path("../ros2/logs/rounds_5hz"), 10: Path("../ros2/logs/rounds_10hz")}   # folders with r{round}_{mode}.json (included in this zip)
OUT         = ROOT / "outputs" / "master"          # tables, figures and the cache are written here
# ----------------------------------------------------------------------------------
QUICK = False          # True: 40 test images, 1 epoch, 5 bootstrap resamples (dry run only)
TRAIN_IF_MISSING = True
SEEDS, LAMS = (0, 1, 2), (0, 1, 3, 10)

OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEV_ARG = 0 if dev.type == "cuda" else "cpu"
IMG_TEST, LAB_TEST = str(DUO_DIR / "images/test"), str(DUO_DIR / "labels/test")
names_t = sorted(f for f in os.listdir(IMG_TEST) if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
if QUICK:
    names_t = names_t[:40]
EPOCHS = 1 if QUICK else 5
N_BOOT = 5 if QUICK else 300
print(f"device {dev} | {len(names_t)} DUO test images | QUICK={QUICK}")

# ---------------------------------------------------------------- results cache
CACHE_FILE = OUT / "results_cache.json"
_cache = json.load(open(CACHE_FILE)) if CACHE_FILE.exists() and not QUICK else {}
def cached(key, fn):
    """Run fn() once; later runs read the result from the cache file."""
    if key not in _cache:
        _cache[key] = fn()
        if not QUICK:
            json.dump(_cache, open(CACHE_FILE, "w"), indent=1)
    return _cache[key]

# ---------------------------------------------------------------- numbers printed in the report (for the self-checks)
PAPER = {
 "T3": {"Raw": (63.9, 83.9), "Resize-only": (61.2, 82.1), "CLAHE": (50.7, 72.8), "Gray-world": (34.5, 50.6),
        "Frozen enhancer": (31.0, 44.7), "l=0": (63.2, 83.4), "l=1": (62.9, 83.1), "l=3": (62.1, 82.4), "l=10": (57.6, 77.6)},
 "T4": {"0": (27.42, 0.963, 11.23, 0.0022), "1": (23.43, 0.950, 19.42, 0.0061), "3": (22.24, 0.940, 27.55, 0.0129),
        "10": (19.36, 0.911, 58.40, 0.0371), "None": (16.51, 0.878, 110.34, 0.0806)},
 "T5": {"Raw (256)": (0.227, 2.86), "Frozen enhancer": (0.189, 2.70), "DFA-16 l=1": (0.189, 3.00), "DFA-16 l=0": (0.217, 3.09),
        "CLAHE": (0.267, 5.59), "Gray-world": (0.135, 2.93)},
 "T6": {"YOLOv8n": (63.9, 31.0, 62.9, 62.1, 57.6), "YOLO11s": (64.4, 32.8, 62.9, 61.7, 57.8),
        "YOLO11n": (58.6, 37.9, 57.8, 57.1, 54.1), "YOLO26n": (58.9, 30.4, 57.8, 57.4, 54.3)},
 "T7": {"YOLOv8n-trained": (62.9, 62.9, 57.9, 57.8), "YOLO11s-trained": (62.5, 63.2, 57.8, 58.0)},
 "T10": {"cross": (37.9, 25.6, 37.2), "in-domain RUOD-4 adapter": (57.8, 44.1, 58.1), "in-domain DUO adapter": (57.8, 44.1, 58.1)},
 "T11": {"enhancer params": 219456, "adapter params": 2128, "enhancer GFLOPs": 43.3, "adapter GFLOPs": 0.27, "YOLOv8n GFLOPs": 8.6},
 "T9": {"Frozen enhancer": 0.454, "Colour transform (12)": 0.682, "Pixel adapter (115)": 0.687, "Feature hidden 2 (322)": 0.750,
        "Feature hidden 8 (1,096)": 0.764, "Feature hidden 16 (2,128)": 0.775, "Whole enhancer fine-tuned": 0.778, "Raw images": 0.845},
}
CHECKS = []
def check(section, name, got, ref, tol):
    """Print computed vs report value; tol=None means informational (hardware dependent)."""
    d = got - ref
    ok = None if tol is None else abs(d) <= tol
    mark = "info" if ok is None else ("OK " if ok else "DIFF")
    CHECKS.append((section, name, round(float(got), 4), ref, round(float(d), 4), mark))
    print(f"   [{mark}] {name:34s} computed {got:10.4f} | report {ref:10.4f} | diff {d:+.4f}")

# ======== 02_models_enhancer_adapter_forward_hook_data_helpers ========
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from torch.utils.data import Dataset, DataLoader
try:                                   # same evaluator family as Ultralytics (report: faster-coco-eval 1.8.0)
    from faster_coco_eval import COCO, COCOeval_faster as COCOeval
except Exception:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

class TinyAdapter(nn.Module):
    """DFA-16 when hidden=16 and k=1: residual bottleneck F' = F + W2 relu(W1 F); W2 starts at zero."""
    def __init__(self, c, hidden, k=1):
        super().__init__()
        self.down = nn.Conv2d(c, hidden, k, padding=k // 2); self.act = nn.ReLU(); self.up = nn.Conv2d(hidden, c, k, padding=k // 2)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)
    def forward(self, x):
        return x + self.up(self.act(self.down(x)))

class PixelAdapter(nn.Module):
    """Image-side residual adapter with kxk convolutions (3->hidden->3). 3x3 with hidden 38 = 2,093 parameters; 1x1 with hidden 16 = 115."""
    def __init__(self, hidden=38, k=3):
        super().__init__()
        self.a = nn.Conv2d(3, hidden, k, padding=k // 2); self.act = nn.ReLU(); self.b = nn.Conv2d(hidden, 3, k, padding=k // 2)
        nn.init.zeros_(self.b.weight); nn.init.zeros_(self.b.bias)
    def forward(self, y):
        return y + self.b(self.act(self.a(y)))

class ColorTransform(nn.Module):
    """12 parameters: a 3x3 colour matrix and a bias, starting at the identity."""
    def __init__(self):
        super().__init__()
        self.m = nn.Parameter(torch.eye(3)); self.b = nn.Parameter(torch.zeros(3))
    def forward(self, y):
        return torch.einsum("ij,bjhw->bihw", self.m, y) + self.b.view(1, 3, 1, 1)

def n_params(m):
    return sum(p.numel() for p in m.parameters())

def load_enhancer():
    """Frozen Shallow-UWnet, loaded exactly as in the ROS node."""
    sys.path.insert(0, str(SUWN_DIR))
    import model as uw_model
    obj = torch.load(str(SUWN_DIR / "snapshots" / "model.ckpt"), map_location="cpu", weights_only=False)
    if isinstance(obj, nn.Module):
        enh = obj
    else:
        enh = uw_model.UWnet(); enh.load_state_dict(obj)
    if isinstance(enh, nn.DataParallel):
        enh = enh.module
    enh = enh.to(dev).eval()
    for p in enh.parameters():
        p.requires_grad_(False)
    return enh

def conv64_list(enh):
    return [m for m in enh.modules() if isinstance(m, nn.Conv2d) and m.out_channels == 64]

def find_out_conv(enh):
    convs = [m for m in enh.modules() if isinstance(m, nn.Conv2d)]
    c3 = [m for m in convs if m.out_channels == 3]
    return (c3 or convs)[-1]

def SQUASH(im):
    """Resize to 256x256 (the enhancer's resolution). Must be the same resize that was used when the adapters were trained."""
    return im.resize((256, 256), Image.BILINEAR)

class EnhPipe:
    """256x256 squash -> enhancer (+ adapter) -> resize back to the original size, 8-bit like a saved PNG.
    where: 'none' (frozen enhancer), 'last' (adapter on the input of the output conv = DFA-16), 'early'/'mid', or 'pixel' (on the output image)."""
    def __init__(self, enh, adapter=None, where="none"):
        self.enh, self.ad, self.where, self.on, self.handle = enh, adapter, where, False, None
        if adapter is not None and where == "last":
            self.handle = find_out_conv(enh).register_forward_pre_hook(self._pre)
        elif adapter is not None and where in ("early", "mid"):
            cs = conv64_list(enh); self.handle = (cs[0] if where == "early" else cs[len(cs) // 2]).register_forward_hook(self._post)
    def _pre(self, m, inp):
        return (self.ad(inp[0]),) if self.on else None
    def _post(self, m, inp, out):
        return self.ad(out) if self.on else None
    def run256(self, x, adapter_on=True):
        self.on = adapter_on and self.ad is not None and self.where in ("last", "early", "mid")
        y = self.enh(x)
        if self.where == "pixel" and adapter_on and self.ad is not None:
            y = self.ad(y)
        return y
    def close(self):
        if self.handle is not None:
            self.handle.remove(); self.handle = None
    @torch.no_grad()
    def small(self, im):                       # 256x256 uint8 result (used for image-quality metrics)
        x = TF.to_tensor(SQUASH(im)).unsqueeze(0).to(dev)
        return (self.run256(x).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    @torch.no_grad()
    def __call__(self, im):
        W, H = im.size
        x = TF.to_tensor(SQUASH(im)).unsqueeze(0).to(dev)
        y = F.interpolate(self.run256(x).clamp(0, 1), size=(H, W), mode="bicubic", align_corners=False).clamp(0, 1)
        return (y[0].permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)

def resize_only(im):                           # control: squash to 256x256 and back, no enhancer
    return np.asarray(SQUASH(im).resize(im.size, Image.BICUBIC))

def classical(kind, small=False):
    """CLAHE and gray-world, applied in the same 256x256 path as the enhancer."""
    def f(im):
        W, H = im.size; sq = np.asarray(SQUASH(im))
        if kind == "clahe":
            lab = cv2.cvtColor(sq, cv2.COLOR_RGB2LAB); lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            mean = sq.reshape(-1, 3).mean(0); out = np.clip(sq * (mean.mean() / mean), 0, 255).astype(np.uint8)
        return out if small else np.asarray(Image.fromarray(out).resize((W, H), Image.BICUBIC))
    return f

def read_labels(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return np.zeros((0, 5), np.float32)
    return np.loadtxt(path, ndmin=2, dtype=np.float32).reshape(-1, 5)

_det_cache = {}
def get_det(name_or_path):
    k = str(name_or_path)
    if k not in _det_cache:
        _det_cache[k] = YOLO(str(DET.get(name_or_path, name_or_path)))
    return _det_cache[k]

def adapter_path(seed, lam, tag=""):
    return ADAPTER_DIR / f"feat_h16_s{seed}_lam{lam}{tag}.pt"

def load_adapter(path):
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    sd = ck["state"] if isinstance(ck, dict) and "state" in ck else ck
    ad = TinyAdapter(sd["down.weight"].shape[1], sd["down.weight"].shape[0], sd["down.weight"].shape[2]); ad.load_state_dict(sd)
    return ad.to(dev).eval()

print("models ready")

# ======== 03_coco_style_evaluation ========
CLASS_ABBR = ["Ho", "Ec", "Sc", "St"]      # holothurian, echinus, scallop, starfish

def collect(proc_fn, names, img_dir=IMG_TEST, lab_dir=LAB_TEST, det=None, nc=4):
    """Per-image ground truth and detections (top 100 by score, as COCO AP uses)."""
    det = det or get_det("YOLOv8n")
    images, gann, gdet = [], defaultdict(list), defaultdict(list)
    for i, n in enumerate(names):
        im = Image.open(f"{img_dir}/{n}").convert("RGB"); W, H = im.size
        images.append(dict(id=i, width=W, height=H, file_name=n))
        for c, cx, cy, w, h in read_labels(f"{lab_dir}/{os.path.splitext(n)[0]}.txt"):
            bw, bh = float(w) * W, float(h) * H
            gann[i].append(dict(category_id=int(c), iscrowd=0, area=bw * bh, bbox=[float(cx) * W - bw / 2, float(cy) * H - bh / 2, bw, bh]))
        arr = np.asarray(im) if proc_fn is None else proc_fn(im)
        r = det.predict(cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2BGR), imgsz=640, conf=0.001, iou=0.7, max_det=300,
                        verbose=False, device=DEV_ARG)[0]
        if r.boxes is not None and len(r.boxes):
            sc = r.boxes.conf.cpu().numpy(); order = np.argsort(-sc)[:100]
            xyxy, cl = r.boxes.xyxy.cpu().numpy()[order], r.boxes.cls.cpu().numpy().astype(int)[order]
            for (x1, y1, x2, y2), s, c in zip(xyxy, sc[order], cl):
                gdet[i].append(dict(category_id=int(c), score=float(s), bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)]))
    return images, gann, gdet

def ap_stats(idx, data, nc=4, backend=None):
    """COCO metrics (percent) on the images in idx (repeats allowed, used by the bootstrap)."""
    images, gann, gdet = data
    ims, an, dt, aid = [], [], [], 1
    for new, i in enumerate(idx):
        im = dict(images[i]); im["id"] = new; ims.append(im)
        for a in gann[i]:
            b = dict(a); b["image_id"] = new; b["id"] = aid; aid += 1; an.append(b)
        for d in gdet[i]:
            e = dict(d); e["image_id"] = new; dt.append(e)
    COCO_cls, CO = backend or (COCO, COCOeval)
    gt = COCO_cls(); gt.dataset = dict(images=ims, annotations=an, categories=[dict(id=k, name=str(k)) for k in range(nc)])
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        if not dt:
            return dict(AP=0, AP50=0, AP75=0, APS=0, APM=0, APL=0, **{k: 0 for k in CLASS_ABBR})
        ev = CO(gt, gt.loadRes(dt), "bbox"); ev.evaluate(); ev.accumulate(); ev.summarize()
    s = ev.stats
    prec = ev.eval["precision"]                      # [IoU, recall, class, area, maxDets]
    per = []
    for k in range(nc):
        p = prec[:, :, k, 0, 2]; p = p[p > -1]; per.append(100 * float(p.mean()) if p.size else 0.0)
    out = dict(AP=100 * s[0], AP50=100 * s[1], AP75=100 * s[2], APS=100 * s[3], APM=100 * s[4], APL=100 * s[5])
    out.update({a: v for a, v in zip(CLASS_ABBR, per)})
    return {k: float(v) for k, v in out.items()}

def coco_eval(proc_fn, names=None, img_dir=IMG_TEST, lab_dir=LAB_TEST, det=None):
    names = names or names_t
    data = collect(proc_fn, names, img_dir, lab_dir, det)
    return ap_stats(list(range(len(names))), data)

print("evaluation ready")

# ======== 04_adapter_training_loop_detection_plus_L1 ========
DIVIDE_BY_BS = False   # Ultralytics returns the detection loss multiplied by the batch size; set True only if your original training divided it

class DUOTrain(Dataset):
    def __init__(self, split, root=None):
        root = Path(root or DUO_DIR)
        self.dir, self.lab = str(root / "images" / split), str(root / "labels" / split)
        self.names = sorted(f for f in os.listdir(self.dir) if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
        if QUICK:
            self.names = self.names[:16]
    def __len__(self):
        return len(self.names)
    def __getitem__(self, i):
        n = self.names[i]; im = Image.open(f"{self.dir}/{n}").convert("RGB"); W, H = im.size
        return TF.to_tensor(SQUASH(im)), (H, W), torch.from_numpy(read_labels(f"{self.lab}/{os.path.splitext(n)[0]}.txt"))

def collate(b):
    return torch.stack([t[0] for t in b]), [t[1] for t in b], [t[2] for t in b]

def det_batch(y, sizes, labels, size=640):
    """Letterbox the enhanced 256x256 images to 640x640 and build the YOLO loss batch (labels follow the letterbox)."""
    imgs, bi, cl, bb = [], [], [], []
    for k, (y1, (H, W), lab) in enumerate(zip(y, sizes, labels)):
        r = size / max(H, W); nh, nw = round(H * r), round(W * r)
        z = F.interpolate(y1[None], size=(nh, nw), mode="bicubic", align_corners=False).clamp(0, 1)
        top, left = (size - nh) // 2, (size - nw) // 2
        imgs.append(F.pad(z, (left, size - nw - left, top, size - nh - top), value=114 / 255.0))
        if len(lab):
            l = lab.to(y.device)
            bi.append(torch.full((len(l),), float(k), device=y.device)); cl.append(l[:, 0:1])
            bb.append(torch.stack([(l[:, 1] * nw + left) / size, (l[:, 2] * nh + top) / size, l[:, 3] * nw / size, l[:, 4] * nh / size], 1))
    z0 = torch.zeros(0, device=y.device)
    return dict(img=torch.cat(imgs), batch_idx=torch.cat(bi) if bi else z0, cls=torch.cat(cl) if cl else z0.view(0, 1),
                bboxes=torch.cat(bb) if bb else z0.view(0, 4))

def load_loss_detector(weights, unfreeze_last=0):
    """Detector prepared for loss computation: frozen (also its batch-norm statistics), optionally the last k layers trainable."""
    yolo = YOLO(str(DET.get(weights, weights))); det = yolo.model.to(dev)
    orig_args = det.args; det.args = get_cfg()
    for p in det.parameters():
        p.requires_grad_(False)
    layers = list(det.model)
    for lyr in (layers[-unfreeze_last:] if unfreeze_last else []):
        for p in lyr.parameters():
            p.requires_grad_(True)
    det.train()
    for m in det.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
    return yolo, det, orig_args

def train_adapter(enh, where="last", hidden=16, lam=1.0, epochs=None, bs=4, lr=1e-3, seed=0, det_weights="YOLOv8n",
                  train_root=None, adapter=None, finetune_enh=False, unfreeze_det=0, no_adapter=False, verbose=True):
    """Returns (adapter, EnhPipe, trained enhancer). adapter=None builds DFA-style TinyAdapter (where in last/early/mid) or the 3x3 PixelAdapter (where='pixel')."""
    epochs = epochs or EPOCHS
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    enh_ref = enh
    if finetune_enh:                                       # whole-enhancer fine-tuning: the trainable copy is trained, the original is the L1 reference
        enh = copy.deepcopy(enh_ref)
        for p in enh.parameters():
            p.requires_grad_(True)
        adapter, where = None, "none"
    elif adapter is None and not no_adapter:
        C = find_out_conv(enh).in_channels if where == "last" else 64
        adapter = PixelAdapter(hidden or 38) if where == "pixel" else TinyAdapter(C, hidden, 1)
    if no_adapter:
        adapter, where = None, "none"
    ad = adapter.to(dev) if adapter is not None else None
    pipe = EnhPipe(enh, ad, where)
    yolo, det, orig_args = load_loss_detector(det_weights, unfreeze_det)
    params = [p for p in (ad.parameters() if ad is not None else [])] + ([p for p in enh.parameters()] if finetune_enh else [])
    groups = [dict(params=params, lr=lr)]
    det_params = [p for p in det.parameters() if p.requires_grad]
    if det_params:
        groups.append(dict(params=det_params, lr=lr / 10))
    groups = [g for g in groups if g["params"]]
    n_tr = sum(p.numel() for g in groups for p in g["params"])
    if verbose:
        print(f"training: where={where}, trainable parameters {n_tr:,}, lambda={lam}, seed={seed}, detector={det_weights}")
    tr = DataLoader(DUOTrain("train", train_root), batch_size=bs, shuffle=True, collate_fn=collate)
    va = DataLoader(DUOTrain("val", train_root), batch_size=bs, shuffle=False, collate_fn=collate)
    opt = torch.optim.Adam(groups); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(tr))
    mods = {k: m for k, m in (("ad", ad), ("enh", enh if finetune_enh else None), ("det", det if det_params else None)) if m is not None}

    def objective(x, sizes, labels):
        x = x.to(dev)
        with torch.no_grad():
            y_ref = (enh_ref(x) if finetune_enh else pipe.run256(x, adapter_on=False)).clamp(0, 1)
        y = pipe.run256(x, adapter_on=True)
        y = y + (y.clamp(0, 1) - y).detach()                # straight-through clamp
        ld = det.loss(det_batch(y, sizes, labels), None)[0]
        if DIVIDE_BY_BS:
            ld = ld / len(x)
        return ld + lam * (y - y_ref).abs().mean()

    def det_mode():                                        # the loss needs the raw head outputs; batch-norm statistics stay frozen
        det.train()
        for m in det.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    best, best_state = 1e18, None
    for ep in range(epochs):
        for m in mods.values():
            m.train()
        det_mode()
        run = 0.0
        for x, sizes, labels in tr:
            loss = objective(x, sizes, labels)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 10.0)
            opt.step(); sched.step(); run += float(loss)
        for m in mods.values():
            m.eval()
        det_mode()
        v, nb = 0.0, 0
        with torch.no_grad():
            for x, sizes, labels in va:
                v += float(objective(x, sizes, labels)); nb += 1
        v /= max(nb, 1)
        if verbose:
            print(f"   epoch {ep + 1}/{epochs}  train {run / max(len(tr), 1):.3f}  val objective {v:.3f}")
        if v < best:
            best, best_state = v, {k: copy.deepcopy(m.state_dict()) for k, m in mods.items()}
    for k, m in mods.items():
        m.load_state_dict(best_state[k]); m.eval()
    det.eval(); det.args = orig_args
    train_adapter.last_yolo = yolo
    return ad, pipe, enh

def save_adapter(ad, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": ad.state_dict()}, str(path))

print("trainer ready")

# ======== 05_ensure_detectors_and_adapters ========
def ensure_detectors():
    for name, path in DET.items():
        if Path(path).exists():
            print(f"  found    {name}: {path}"); continue
        if not TRAIN_IF_MISSING:
            print(f"  MISSING  {name}: {path}"); continue
        rc = DET_RECIPE[name]
        print(f"  training {name} ({rc['epochs']} epochs, batch {rc['batch']}) ...")
        proj = Path(path).parent / "_runs"
        YOLO(rc["start"]).train(data=str(DATA_YAML), epochs=1 if QUICK else rc["epochs"], batch=rc["batch"], imgsz=640, seed=0,
                                project=str(proj), name=name, exist_ok=True)
        shutil.copy(proj / name / "weights" / "best.pt", path)

def ensure_adapters(enh):
    for lam in LAMS:
        for seed in SEEDS:
            p = adapter_path(seed, lam)
            if p.exists():
                print(f"  found    {p.name}"); continue
            if not TRAIN_IF_MISSING:
                print(f"  MISSING  {p.name}"); continue
            ad, pipe, _ = train_adapter(enh, "last", 16, lam=float(lam), seed=seed); pipe.close(); save_adapter(ad, p)

enh = load_enhancer()
print("detectors:"); ensure_detectors()
print("adapters (YOLOv8n-trained):"); ensure_adapters(enh)

# ======== 06_table3_duo_test_AP_lambda_sweep ========
DET8 = get_det("YOLOv8n")
enh = load_enhancer()

def eval_adapter(seed, lam, det="YOLOv8n", tag="", where="last"):
    def run():
        pipe = EnhPipe(enh, load_adapter(adapter_path(seed, lam, tag)), where)
        try:
            return coco_eval(pipe, det=get_det(det))
        finally:
            pipe.close()
    return cached(f"ap::{det}::s{seed}::l{lam}{tag}", run)

def eval_frozen(det="YOLOv8n"):
    def run():
        pipe = EnhPipe(enh, None, "none"); return coco_eval(pipe, det=get_det(det))
    return cached(f"ap::{det}::frozen", run)

def eval_raw(det="YOLOv8n"):
    return cached(f"ap::{det}::raw", lambda: coco_eval(None, det=get_det(det)))

base = {
    "Raw images": eval_raw(),
    "Resize-only control (256x256)": cached("ap::YOLOv8n::resize", lambda: coco_eval(resize_only)),
    "CLAHE (256x256)": cached("ap::YOLOv8n::clahe", lambda: coco_eval(classical("clahe"))),
    "Gray-world (256x256)": cached("ap::YOLOv8n::gray", lambda: coco_eval(classical("gray"))),
    "Frozen enhancer": eval_frozen(),
}
COLS = ["AP", "AP50", "AP75", "APS", "APM", "APL"] + CLASS_ABBR
rows = {"Best in DUO benchmark [1] (copied)": dict(zip(COLS, [58.6, 80.2, 66.7, 51.2, 61.6, 56.3, 58.6, 69.1, 43.0, 65.3]))}
rows.update(base)
lam_stats = {}
for lam in LAMS:
    runs = [eval_adapter(s, lam) for s in SEEDS if adapter_path(s, lam).exists()]
    lam_stats[lam] = {c: (np.mean([r[c] for r in runs]), np.std([r[c] for r in runs])) for c in COLS}
    rows[f"Adapter, lambda={lam} ({len(runs)} seeds)"] = {c: lam_stats[lam][c][0] for c in COLS}

def fmt(name, r):
    if name.startswith("Adapter"):
        lam = int(re.search(r"lambda=(\d+)", name).group(1))
        return [f"{lam_stats[lam][c][0]:.1f}+-{lam_stats[lam][c][1]:.1f}" for c in COLS]
    return [f"{r[c]:.1f}" for c in COLS]
T3 = pd.DataFrame([fmt(k, v) for k, v in rows.items()], index=list(rows), columns=COLS)
T3.to_csv(OUT / "table3_duo_main.csv"); display(T3)

print("self-check against the report (AP, AP50):")
for name, key in (("Raw images", "Raw"), ("Resize-only control (256x256)", "Resize-only"), ("CLAHE (256x256)", "CLAHE"),
                  ("Gray-world (256x256)", "Gray-world"), ("Frozen enhancer", "Frozen enhancer")):
    check("T3", f"{key} AP", rows[name]["AP"], PAPER["T3"][key][0], 0.3); check("T3", f"{key} AP50", rows[name]["AP50"], PAPER["T3"][key][1], 0.3)
for lam in LAMS:
    k = f"l={lam}"
    check("T3", f"lambda={lam} AP", lam_stats[lam]["AP"][0], PAPER["T3"][k][0], 0.3); check("T3", f"lambda={lam} AP50", lam_stats[lam]["AP50"][0], PAPER["T3"][k][1], 0.3)

# ---- Fig. 3: effect of lambda
fig, ax = plt.subplots(figsize=(4.4, 3.0))
xs = list(range(len(LAMS))); m = [lam_stats[l]["AP"][0] for l in LAMS]; s = [lam_stats[l]["AP"][1] for l in LAMS]
ax.errorbar(xs, m, yerr=s, marker="o", color="#1a9a8a", lw=2, capsize=3)
for x, v in zip(xs, m):
    ax.annotate(f"{v:.1f}", (x, v), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8)
ax.axhline(base["Raw images"]["AP"], ls="--", color="#12355b"); ax.text(len(LAMS) - 1.05, base["Raw images"]["AP"] + 0.15, f"Raw {base['Raw images']['AP']:.1f}", ha="right", fontsize=8, color="#12355b")
ax.axhline(base["Resize-only control (256x256)"]["AP"], ls=":", color="gray"); ax.text(len(LAMS) - 1.05, base["Resize-only control (256x256)"]["AP"] + 0.15, f"Resize-only {base['Resize-only control (256x256)']['AP']:.1f}", ha="right", fontsize=8, color="gray")
ax.set_xticks(xs); ax.set_xticklabels([str(l) for l in LAMS]); ax.set_xlabel("regularization weight $\\lambda$"); ax.set_ylabel("AP (COCO-style)")
ax.spines[["top", "right"]].set_visible(False); plt.tight_layout(); plt.savefig(OUT / "fig3_lambda.png", dpi=200); plt.show()

# ======== 07_table4_psnr_ssim_fid_kid ========
from torchmetrics.functional.image import peak_signal_noise_ratio as tm_psnr, structural_similarity_index_measure as tm_ssim
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance

def quality_vs_raw(pipe):
    ps, ss = [], []
    fid = FrechetInceptionDistance(feature=2048).to(dev); kid = KernelInceptionDistance(subset_size=min(100, len(names_t)), feature=2048).to(dev)
    for i in range(0, len(names_t), 25):
        raw, enh_ = [], []
        for n in names_t[i:i + 25]:
            im = Image.open(f"{IMG_TEST}/{n}").convert("RGB")
            raw.append(np.asarray(SQUASH(im))); enh_.append(pipe.small(im))
        r = torch.from_numpy(np.stack(raw)).permute(0, 3, 1, 2).to(dev); e = torch.from_numpy(np.stack(enh_)).permute(0, 3, 1, 2).to(dev)
        ps.append(tm_psnr(e.float(), r.float(), data_range=255.0, dim=(1, 2, 3), reduction="none").cpu().numpy())
        ss.append(tm_ssim(e.float(), r.float(), data_range=255.0, reduction="none").cpu().numpy())
        fid.update(r, real=True); fid.update(e, real=False); kid.update(r, real=True); kid.update(e, real=False)
    return dict(PSNR=float(np.concatenate(ps).mean()), SSIM=float(np.concatenate(ss).mean()), FID=float(fid.compute()), KID=float(kid.compute()[0]))

t4 = {}
for lam in list(LAMS) + ["None"]:
    def run(lam=lam):
        pipe = EnhPipe(enh, None, "none") if lam == "None" else EnhPipe(enh, load_adapter(adapter_path(0, lam)), "last")
        try:
            return quality_vs_raw(pipe)
        finally:
            pipe.close()
    t4[str(lam)] = cached(f"quality::{lam}", run)
T4 = pd.DataFrame(t4).T.round(4); T4.index.name = "lambda"; T4.to_csv(OUT / "table4_quality_vs_raw.csv"); display(T4)
print("self-check against the report:")
for k, ref in PAPER["T4"].items():
    for col, r, tol in zip(("PSNR", "SSIM", "FID", "KID"), ref, (0.4, 0.01, 3.0, 0.004)):
        check("T4", f"lambda={k} {col}", t4[k][col], r, tol)

# ======== 08_table5_uciqe_uiqm_no_reference ========
try:
    from quality_scores import uciqe, uiqm_style
    print("using your quality_scores.py")
except Exception:
    print("quality_scores.py not found: using the built-in re-implementations")
    def uciqe(rgb):
        lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        L, a, b = lab[..., 0] / 100.0, lab[..., 1] / 100.0, lab[..., 2] / 100.0
        chroma = np.sqrt(a * a + b * b); l = np.sort(L.ravel()); k = max(1, int(0.01 * l.size))
        sat = chroma / (np.sqrt(chroma ** 2 + L ** 2) + 1e-6)
        return float(0.4680 * chroma.std() + 0.2745 * (l[-k:].mean() - l[:k].mean()) + 0.2576 * sat.mean())
    def _trim_mean(x, a=0.1):
        x = np.sort(x.ravel()); k = int(a * x.size); x = x[k:x.size - k]; return x.mean(), x.var()
    def _eme(ch, blk=8):
        h, w = ch.shape; h, w = h - h % blk, w - w % blk; v = ch[:h, :w].reshape(h // blk, blk, w // blk, blk).transpose(0, 2, 1, 3).reshape(-1, blk * blk)
        mx, mn = v.max(1), v.min(1); ok = (mx > 0) & (mn > 0); return float(2.0 / v.shape[0] * np.sum(np.log(mx[ok] / mn[ok]))) if ok.any() else 0.0
    def uiqm_style(rgb):
        im = rgb.astype(np.float64); R, G, B = im[..., 0], im[..., 1], im[..., 2]
        mrg, vrg = _trim_mean(R - G); myb, vyb = _trim_mean((R + G) / 2 - B)
        uicm = -0.0268 * np.sqrt(mrg ** 2 + myb ** 2) + 0.1586 * np.sqrt(vrg + vyb)
        sob = lambda c: np.hypot(cv2.Sobel(c, cv2.CV_64F, 1, 0), cv2.Sobel(c, cv2.CV_64F, 0, 1))
        uism = sum(w * _eme(sob(c) * c) for w, c in ((0.299, R), (0.587, G), (0.114, B)))
        gray = im.mean(2); h, w = gray.shape; v = gray[:h - h % 8, :w - w % 8].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
        uicon = float(np.mean((v.max(1) - v.min(1)) / (v.max(1) + v.min(1) + 1e-6)))        # simplified contrast term
        return float(0.0282 * uicm + 0.2953 * uism + 3.5753 * uicon)

names_nr = names_t[:300]
def nr_scores(small_fn):
    u, q = [], []
    for n in names_nr:
        arr = small_fn(Image.open(f"{IMG_TEST}/{n}").convert("RGB")); u.append(uciqe(arr)); q.append(uiqm_style(arr))
    return dict(UCIQE=float(np.mean(u)), UCIQE_sd=float(np.std(u)), UIQM=float(np.mean(q)), UIQM_sd=float(np.std(q)))

def csmall(kind):
    return classical(kind, small=True)

def pipe_small(lam):
    pipe = EnhPipe(enh, None, "none") if lam is None else EnhPipe(enh, load_adapter(adapter_path(0, lam)), "last")
    return pipe

t5 = {}
t5["Raw (256)"] = cached("nr::raw", lambda: nr_scores(lambda im: np.asarray(SQUASH(im))))
for label, lam in (("Frozen enhancer", None), ("DFA-16 l=1", 1), ("DFA-16 l=0", 0)):
    def run(lam=lam):
        p = pipe_small(lam)
        try:
            return nr_scores(p.small)
        finally:
            p.close()
    t5[label] = cached(f"nr::{label}", run)
t5["CLAHE"] = cached("nr::clahe", lambda: nr_scores(csmall("clahe")))
t5["Gray-world"] = cached("nr::gray", lambda: nr_scores(csmall("gray")))
T5 = pd.DataFrame({k: [f"{v['UCIQE']:.3f}+-{v['UCIQE_sd']:.3f}", f"{v['UIQM']:.2f}+-{v['UIQM_sd']:.2f}"] for k, v in t5.items()}, index=["UCIQE", "UIQM-style"]).T
T5.to_csv(OUT / "table5_no_reference.csv"); display(T5)
print("self-check against the report (informational unless you supplied your own functions):")
for k, (u, q) in PAPER["T5"].items():
    check("T5", f"{k} UCIQE", t5[k]["UCIQE"], u, None); check("T5", f"{k} UIQM-style", t5[k]["UIQM"], q, None)

# ======== 09_fig4_qualitative ========
QUAL_NAMES = None            # EDIT (optional): e.g. ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
rng = np.random.default_rng(0)
qn = QUAL_NAMES or [names_t[i] for i in rng.choice(len(names_t), 4, replace=False)]
p_fro = EnhPipe(enh, None, "none"); p_dfa = EnhPipe(enh, load_adapter(adapter_path(0, 1)), "last")
fig, axes = plt.subplots(len(qn), 3, figsize=(10.5, 1.9 * len(qn)))
for i, n in enumerate(qn):
    im = Image.open(f"{IMG_TEST}/{n}").convert("RGB")
    for j, arr in enumerate((np.asarray(im), p_fro(im), p_dfa(im))):
        r = DET8.predict(cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2BGR), imgsz=640, conf=0.25, iou=0.7, verbose=False, device=DEV_ARG)[0]
        axes[i, j].imshow(cv2.cvtColor(r.plot(), cv2.COLOR_BGR2RGB)); axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
for j, t in enumerate(["Raw", "Frozen enhancer", "Enhanced + DFA-16 (lambda=1)"]):
    axes[0, j].set_title(t, fontsize=10)
plt.tight_layout(); plt.savefig(OUT / "fig4_qualitative.png", dpi=200); plt.show()
p_fro.close(); p_dfa.close(); print("images:", qn)

# ======== 10_table6_cross_detector_transfer ========
t6 = {}
for d in DET:
    raw, fro = eval_raw(d), eval_frozen(d)
    l1 = [eval_adapter(s, 1, d) for s in SEEDS if adapter_path(s, 1).exists()]
    seeds_other = SEEDS if d == "YOLOv8n" else (0,)
    l3 = [eval_adapter(s, 3, d) for s in seeds_other if adapter_path(s, 3).exists()]
    l10 = [eval_adapter(s, 10, d) for s in seeds_other if adapter_path(s, 10).exists()]
    mean = lambda runs, k: float(np.mean([r[k] for r in runs]))
    t6[d] = dict(raw=raw, fro=fro, l1=(mean(l1, "AP"), float(np.std([r["AP"] for r in l1])), mean(l1, "AP50")),
                 l3=(mean(l3, "AP"), mean(l3, "AP50")), l10=(mean(l10, "AP"), mean(l10, "AP50")))
T6 = pd.DataFrame({d: [f"{v['raw']['AP']:.1f}/{v['raw']['AP50']:.1f}", f"{v['fro']['AP']:.1f}/{v['fro']['AP50']:.1f}",
                       f"{v['l1'][0]:.1f}+-{v['l1'][1]:.1f}/{v['l1'][2]:.1f}", f"{v['l3'][0]:.1f}/{v['l3'][1]:.1f}",
                       f"{v['l10'][0]:.1f}/{v['l10'][1]:.1f}", f"{v['l1'][0] - v['fro']['AP']:.1f}"] for d, v in t6.items()},
                  index=["Raw", "Enhancer", "lambda=1", "lambda=3", "lambda=10", "Rec."]).T
T6.to_csv(OUT / "table6_transfer.csv"); display(T6)
print("self-check against the report (AP):")
for d, (raw, fro, l1, l3, l10) in PAPER["T6"].items():
    v = t6[d]
    for nm, got, ref in (("raw", v["raw"]["AP"], raw), ("enhancer", v["fro"]["AP"], fro), ("lambda=1", v["l1"][0], l1), ("lambda=3", v["l3"][0], l3), ("lambda=10", v["l10"][0], l10)):
        check("T6", f"{d} {nm}", got, ref, 0.4)

# ---- Fig. 5
fig, ax = plt.subplots(figsize=(6.4, 3.4)); w = 0.16; cols = ["#12355b", "#9aa5b1", "#1a9a8a", "#e9c46a", "#e76f51"]
labels = ["Raw", "Frozen enhancer", "Adapter $\\lambda$=1", "Adapter $\\lambda$=3", "Adapter $\\lambda$=10"]
for i, (lab, c) in enumerate(zip(labels, cols)):
    vals = [[v["raw"]["AP"], v["fro"]["AP"], v["l1"][0], v["l3"][0], v["l10"][0]][i] for v in t6.values()]
    ax.bar(np.arange(len(t6)) + (i - 2) * w, vals, w, label=lab, color=c)
ax.set_xticks(range(len(t6))); ax.set_xticklabels(list(t6)); ax.set_ylabel("AP (COCO-style, test)"); ax.legend(ncol=2, fontsize=7, frameon=False)
ax.spines[["top", "right"]].set_visible(False); plt.tight_layout(); plt.savefig(OUT / "fig5_transfer.png", dpi=200); plt.show()

# ======== 11_table7_adapter_trained_against_yolo11s ========
p11 = adapter_path(0, 1, "_vs_yolo11s")
if not p11.exists():
    if TRAIN_IF_MISSING:
        ad, pipe, _ = train_adapter(enh, "last", 16, lam=1.0, seed=0, det_weights="YOLO11s"); pipe.close(); save_adapter(ad, p11)
    else:
        print("MISSING", p11)
t7 = {}
for label, tag in (("YOLOv8n-trained", ""), ("YOLO11s-trained", "_vs_yolo11s")):
    t7[label] = {d: eval_adapter(0, 1, d, tag=tag) for d in DET if adapter_path(0, 1, tag).exists()}
T7 = pd.DataFrame({lab: {d: f"{r['AP']:.1f}/{r['AP50']:.1f}" for d, r in v.items()} for lab, v in t7.items()}).T
T7.to_csv(OUT / "table7_adapter_trained_against.csv"); display(T7)
print("self-check against the report (AP):")
for lab, refs in PAPER["T7"].items():
    for d, ref in zip(DET, refs):
        if d in t7.get(lab, {}):
            check("T7", f"{lab} on {d}", t7[lab][d]["AP"], ref, 0.4)

# ======== 12_table10_ruod4_cross_dataset_and_bootstrap ========
from pycocotools.coco import COCO as COCO_py
from pycocotools.cocoeval import COCOeval as COCOeval_py
RU_IMG, RU_LAB = str(RUOD4_DIR / "images/test"), str(RUOD4_DIR / "labels/test")
ru_names = sorted(f for f in os.listdir(RU_IMG) if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
if QUICK:
    ru_names = ru_names[:30]
print("RUOD-4 test images:", len(ru_names))

if not Path(DET_RUOD4).exists() and TRAIN_IF_MISSING:
    proj = Path(DET_RUOD4).parent / "_runs"
    YOLO("yolov8n.pt").train(data=str(RUOD4_DIR / "data.yaml"), epochs=1 if QUICK else 50, batch=16, imgsz=640, seed=0, project=str(proj), name="ruod4", exist_ok=True)
    shutil.copy(proj / "ruod4" / "weights" / "best.pt", DET_RUOD4)
p_ru = ADAPTER_DIR / "ruod4_h16_s0_lam1.pt"
if not p_ru.exists() and TRAIN_IF_MISSING:
    ad, pipe, _ = train_adapter(enh, "last", 16, lam=1.0, seed=0, det_weights=str(DET_RUOD4), train_root=RUOD4_DIR); pipe.close(); save_adapter(ad, p_ru)

def procs():
    return {"raw": None, "enh": EnhPipe(enh, None, "none"), "duo": EnhPipe(enh, load_adapter(adapter_path(0, 1)), "last"),
            "ru": EnhPipe(enh, load_adapter(p_ru), "last")}
P = procs()
det_duo, det_ru = get_det("YOLOv8n"), get_det(str(DET_RUOD4))
data = {}
for tag, det, keys in (("cross", det_duo, ("raw", "enh", "duo")), ("in", det_ru, ("raw", "enh", "ru", "duo"))):
    for k in keys:
        data[(tag, k)] = collect(P[k], ru_names, RU_IMG, RU_LAB, det)
full = list(range(len(ru_names)))
ap = {key: ap_stats(full, d) for key, d in data.items()}
T10 = pd.DataFrame({"Raw": [f"{ap[('cross','raw')]['AP']:.1f}/{ap[('cross','raw')]['AP50']:.1f}", f"{ap[('in','raw')]['AP']:.1f}/{ap[('in','raw')]['AP50']:.1f}", f"{ap[('in','raw')]['AP']:.1f}/{ap[('in','raw')]['AP50']:.1f}"],
                    "Enhancer": [f"{ap[('cross','enh')]['AP']:.1f}/{ap[('cross','enh')]['AP50']:.1f}", f"{ap[('in','enh')]['AP']:.1f}/{ap[('in','enh')]['AP50']:.1f}", f"{ap[('in','enh')]['AP']:.1f}/{ap[('in','enh')]['AP50']:.1f}"],
                    "Adapter": [f"{ap[('cross','duo')]['AP']:.1f}/{ap[('cross','duo')]['AP50']:.1f}", f"{ap[('in','ru')]['AP']:.1f}/{ap[('in','ru')]['AP50']:.1f}", f"{ap[('in','duo')]['AP']:.1f}/{ap[('in','duo')]['AP50']:.1f}"]},
                   index=["A. Cross-dataset (DUO-trained)", "B. In-domain, RUOD-4 adapter", "B. In-domain, DUO adapter"])
T10.to_csv(OUT / "table10_ruod4.csv"); display(T10)
print("self-check against the report (AP):")
for (name, ref), row in zip(PAPER["T10"].items(), (("cross", "duo"), ("in", "ru"), ("in", "duo"))):
    for col, r, k in zip(("raw", "enhancer", "adapter"), ref, ("raw", "enh", row[1])):
        check("T10", f"{name} {col}", ap[(row[0], k)]["AP"], r, 0.4)

# ---- paired bootstrap, pycocotools evaluator
def boot(A, Bd, n=N_BOOT, seed=0):
    g = np.random.default_rng(seed); d = []
    for _ in range(n):
        idx = g.integers(0, len(full), len(full))
        d.append(ap_stats(idx, A, backend=(COCO_py, COCOeval_py))["AP"] - ap_stats(idx, Bd, backend=(COCO_py, COCOeval_py))["AP"])
    d = np.array(d); return d.mean(), np.percentile(d, [2.5, 97.5])
print(f"\npaired bootstrap, {N_BOOT} resamples (report: +0.2 [-0.3,+0.7], +0.3 [-0.3,+0.7], -0.7 [-1.2,-0.3], +11.6 [10.3,12.8]):")
for label, A, Bd in (("in-domain: RUOD adapter - raw", data[("in", "ru")], data[("in", "raw")]), ("in-domain: DUO adapter - raw", data[("in", "duo")], data[("in", "raw")]),
                     ("cross: DUO adapter - raw", data[("cross", "duo")], data[("cross", "raw")]), ("cross: DUO adapter - enhancer", data[("cross", "duo")], data[("cross", "enh")])):
    m, ci = boot(A, Bd); print(f"   {label:34s} {m:+.1f}  95% [{ci[0]:+.1f}, {ci[1]:+.1f}]")
for pp in P.values():
    if pp is not None:
        pp.close()

# ======== 13_table11_params_gflops_latency ========
from torch.utils.flop_counter import FlopCounterMode

@torch.no_grad()
def gflops(model, shape):
    x = torch.zeros(shape, device=dev)
    with FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / 1e9

def mean_latency(det, proc_fn, names, warm=20):
    ims = [Image.open(f"{IMG_TEST}/{n}").convert("RGB") for n in names]
    def one(im):
        arr = np.asarray(im) if proc_fn is None else proc_fn(im)
        det.predict(cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2BGR), imgsz=640, conf=0.25, verbose=False, device=DEV_ARG)
    for im in ims[:warm]:
        one(im)
    ts = []
    for im in ims:
        if dev.type == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter(); one(im)
        if dev.type == "cuda": torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(ts))

lat_names = names_t[:200]
p_e = EnhPipe(enh, None, "none"); p_a = EnhPipe(enh, load_adapter(adapter_path(0, 1)), "last")
lat = {}
for d in DET:
    lat[d] = cached(f"lat::{d}", lambda d=d: [mean_latency(get_det(d), None, lat_names), mean_latency(get_det(d), p_e, lat_names), mean_latency(get_det(d), p_a, lat_names)])
ad_mod = load_adapter(adapter_path(0, 1))
y8 = copy.deepcopy(get_det("YOLOv8n").model).fuse().eval().to(dev)
for p in y8.parameters():
    p.requires_grad_(False)
t11 = {"enhancer params": n_params(enh), "adapter params": n_params(ad_mod), "YOLOv8n params (fused)": n_params(y8),
       "enhancer GFLOPs (256x256)": gflops(enh, (1, 3, 256, 256)), "adapter GFLOPs (64x256x256)": gflops(ad_mod, (1, 64, 256, 256)), "YOLOv8n GFLOPs (640x640)": gflops(y8, (1, 3, 640, 640))}
l8 = lat["YOLOv8n"]
T11 = pd.DataFrame([["Enhancer (Shallow-UWnet)", f"{t11['enhancer params']:,}", f"{t11['enhancer GFLOPs (256x256)']:.1f}", f"+{l8[1] - l8[0]:.1f}"],
                    ["DFA-16 adapter", f"{t11['adapter params']:,}", f"{t11['adapter GFLOPs (64x256x256)']:.2f}", f"<= {max(l8[2] - l8[1], 0):.1f}"],
                    ["YOLOv8n (fused)", f"{t11['YOLOv8n params (fused)']/1e6:.2f}M", f"{t11['YOLOv8n GFLOPs (640x640)']:.1f}", f"{l8[0]:.1f}"],
                    ["Pipeline: detector only", "", "", f"{l8[0]:.1f}"], ["Pipeline: + enhancer", "", "", f"{l8[1]:.1f}"], ["Pipeline: + enhancer + adapter", "", "", f"{l8[2]:.1f}"]],
                   columns=["Component", "Params", "GFLOPs", "Latency (ms)"]).set_index("Component")
T11.to_csv(OUT / "table11_params_flops_latency.csv"); display(T11)
print("self-check against the report:")
check("T11", "enhancer params", t11["enhancer params"], PAPER["T11"]["enhancer params"], 0); check("T11", "adapter params", t11["adapter params"], PAPER["T11"]["adapter params"], 0)
check("T11", "enhancer GFLOPs", t11["enhancer GFLOPs (256x256)"], PAPER["T11"]["enhancer GFLOPs"], 0.6); check("T11", "adapter GFLOPs", t11["adapter GFLOPs (64x256x256)"], PAPER["T11"]["adapter GFLOPs"], 0.02)
check("T11", "YOLOv8n GFLOPs", t11["YOLOv8n GFLOPs (640x640)"], PAPER["T11"]["YOLOv8n GFLOPs"], 0.6)
for nm, got, ref in (("latency detector only (ms)", l8[0], 24.3), ("latency + enhancer (ms)", l8[1], 29.1), ("latency + enhancer + adapter (ms)", l8[2], 30.2)):
    check("T11", nm, got, ref, None)
print("pipeline FPS across detectors:", {d: round(1000 / v[2], 1) for d, v in lat.items()}, "(report: 25.8 to 33.1)")

fig, ax = plt.subplots(figsize=(6.0, 3.2)); w = 0.26
for i, (lab, c) in enumerate(zip(["Detector only", "+ enhancer", "+ enhancer + adapter"], ["#12355b", "#9aa5b1", "#1a9a8a"])):
    ax.bar(np.arange(len(lat)) + (i - 1) * w, [v[i] for v in lat.values()], w, label=lab, color=c)
ax.set_xticks(range(len(lat))); ax.set_xticklabels(list(lat)); ax.set_ylabel("mean latency (ms)"); ax.legend(fontsize=7, frameon=False, ncol=3)
ax.spines[["top", "right"]].set_visible(False); plt.tight_layout(); plt.savefig(OUT / "fig6_latency.png", dpi=200); plt.show()
p_e.close(); p_a.close()

# ======== 14_table12_ros2_latency_from_logs ========
MODES = ["detector_only", "enhancer", "enhancer_adapter"]
MODE_LABEL = {"detector_only": "Detector only", "enhancer": "Enhancer", "enhancer_adapter": "Enhancer + adapter"}
t12 = {}
for hz, folder in ROS_LOGS.items():
    for m in MODES:
        runs = [json.load(open(p)) for p in sorted(Path(folder).glob(f"r*_{m}.json"))]
        med, mean, p95 = [r["total_median_ms"] for r in runs], [r["total_mean_ms"] for r in runs], [r["total_p95_ms"] for r in runs]
        t12[(hz, m)] = dict(n=len(runs), med=np.mean(med), med_sd=np.std(med, ddof=1), mean=np.mean(mean), mean_sd=np.std(mean, ddof=1), p95=np.mean(p95),
                            enh_ms=np.mean([r["enhancer_ms"] for r in runs]), det_ms=np.mean([r["detector_ms"] for r in runs]))
rows12 = []
for m in MODES:
    row = [MODE_LABEL[m]]
    for hz in ROS_LOGS:
        v = t12[(hz, m)]; row += [f"{v['med']:.1f}+-{v['med_sd']:.1f}", f"{v['mean']:.0f}+-{v['mean_sd']:.0f}", f"{v['p95']:.0f}"]
    rows12.append(row)
T12 = pd.DataFrame(rows12, columns=["Mode"] + [f"{hz} Hz {c}" for hz in ROS_LOGS for c in ("median", "mean", "p95")]).set_index("Mode")
T12.to_csv(OUT / "table12_ros2_latency.csv"); display(T12)
REF12 = {(5, "detector_only"): 38.1, (5, "enhancer"): 57.6, (5, "enhancer_adapter"): 61.1, (10, "detector_only"): 37.1, (10, "enhancer"): 53.5, (10, "enhancer_adapter"): 60.0}
print("self-check against the report (median ms):")
for k, ref in REF12.items():
    if k in t12:
        check("T12", f"{k[0]} Hz {MODE_LABEL[k[1]]} median", t12[k]["med"], ref, 0.06)
print("stage split (mean ms): enhancer stage", {f"{k[0]}Hz {k[1]}": round(v["enh_ms"]) for k, v in t12.items() if k[1] != "detector_only"}, "| detector stage", {f"{k[0]}Hz {k[1]}": round(v["det_ms"]) for k, v in t12.items()})

fig, ax = plt.subplots(figsize=(5.6, 3.4)); w = 0.36
for j, (hz, c) in enumerate(zip(ROS_LOGS, ["#12355b", "#1a9a8a"])):
    xs = np.arange(len(MODES)) + (j - 0.5) * w
    ax.bar(xs, [t12[(hz, m)]["med"] for m in MODES], w, yerr=[t12[(hz, m)]["med_sd"] for m in MODES], capsize=2, color=c, label=f"median, {hz} Hz")
    ax.scatter(xs, [t12[(hz, m)]["mean"] for m in MODES], marker="D", color=["#e9c46a", "#e76f51"][j], edgecolor="k", linewidth=0.5, zorder=3, label=f"mean, {hz} Hz")
ax.set_xticks(range(len(MODES))); ax.set_xticklabels([MODE_LABEL[m] for m in MODES]); ax.set_ylabel("end-to-end latency (ms)"); ax.legend(fontsize=7, frameon=False, ncol=2)
ax.spines[["top", "right"]].set_visible(False); plt.tight_layout(); plt.savefig(OUT / "fig9_ros2_latency.png", dpi=200); plt.show()

# ======== 15_tables8_9_unfreezing_and_structural_ablations ========
RUN_EARLIER = False
EP_FT_DET = 10          # EDIT: epochs used for the detector fine-tuned on enhanced images
EP_LONG = 20            # epochs of the long whole-enhancer fine-tuning of Table IX

import yaml
def ultra_val(proc_fn, yolo, tag):
    """Earlier protocol P0: process the test images, save them as PNG, and run Ultralytics validation. Returns (AP, AP50, mAP50) in percent."""
    d = OUT / "val_tmp" / tag; (d / "images/test").mkdir(parents=True, exist_ok=True); (d / "labels/test").mkdir(parents=True, exist_ok=True)
    for n in names_t:
        im = Image.open(f"{IMG_TEST}/{n}").convert("RGB"); arr = np.asarray(im) if proc_fn is None else proc_fn(im)
        stem = os.path.splitext(n)[0]; Image.fromarray(arr).save(d / "images/test" / f"{stem}.png")
        if os.path.exists(f"{LAB_TEST}/{stem}.txt"):
            shutil.copy(f"{LAB_TEST}/{stem}.txt", d / "labels/test" / f"{stem}.txt")
    names = yaml.safe_load(open(DATA_YAML))["names"]
    yaml.safe_dump({"path": str(d), "train": "images/test", "val": "images/test", "names": names}, open(d / "data.yaml", "w"))
    m = yolo.val(data=str(d / "data.yaml"), imgsz=640, conf=0.001, iou=0.7, verbose=False, plots=False)
    return 100 * float(m.box.map), 100 * float(m.box.map50)

if RUN_EARLIER:
    enh = load_enhancer(); det0 = get_det("YOLOv8n"); res9 = {}; res8 = {}
    # ---------------- Table IX (design of the adapter, lambda=10, mAP50)
    p0 = EnhPipe(enh, None, "none")
    res9["Raw images"] = ultra_val(None, det0, "raw")[1]; res9["Frozen enhancer"] = ultra_val(p0, det0, "frozen")[1]
    variants = [("Colour transform (12)", dict(where="pixel", adapter=ColorTransform())),
                ("Pixel adapter (115)", dict(where="pixel", adapter=PixelAdapter(16, k=1))),
                ("Feature hidden 2 (322)", dict(where="last", hidden=2)), ("Feature hidden 8 (1,096)", dict(where="last", hidden=8)),
                ("Feature hidden 16 (2,128)", dict(where="last", hidden=16))]
    for name, kw in variants:
        ad, pipe, _ = train_adapter(enh, lam=10.0, epochs=EPOCHS, **kw); res9[name] = ultra_val(pipe, det0, name)[1]; pipe.close()
    ad, pipe, e2 = train_adapter(enh, finetune_enh=True, lam=10.0, epochs=1 if QUICK else EP_LONG); res9["Whole enhancer fine-tuned"] = ultra_val(pipe, det0, "ft_enh")[1]; pipe.close()
    # detector fine-tuned on enhanced images (Ultralytics training on a saved enhanced dataset)
    ds = OUT / "enhanced_duo"
    for split in ("train", "val", "test"):
        (ds / "images" / split).mkdir(parents=True, exist_ok=True); (ds / "labels" / split).mkdir(parents=True, exist_ok=True)
        for n in sorted(os.listdir(DUO_DIR / "images" / split))[: (16 if QUICK else None)]:
            stem = os.path.splitext(n)[0]; im = Image.open(DUO_DIR / "images" / split / n).convert("RGB")
            Image.fromarray(p0(im)).save(ds / "images" / split / f"{stem}.png")
            if (DUO_DIR / "labels" / split / f"{stem}.txt").exists():
                shutil.copy(DUO_DIR / "labels" / split / f"{stem}.txt", ds / "labels" / split / f"{stem}.txt")
    yaml.safe_dump({"path": str(ds), "train": "images/train", "val": "images/val", "test": "images/test", "names": yaml.safe_load(open(DATA_YAML))["names"]}, open(ds / "data.yaml", "w"))
    ft = YOLO(str(DET["YOLOv8n"])); ft.train(data=str(ds / "data.yaml"), epochs=1 if QUICK else EP_FT_DET, batch=16, imgsz=640, project=str(OUT / "_runs"), name="det_ft_enhanced", exist_ok=True)
    res9["Detector fine-tuned on enhanced"] = ultra_val(p0, ft, "det_ft")[1]; res9["(its mAP50 on raw images)"] = ultra_val(None, ft, "det_ft_raw")[1]
    p0.close()
    T9 = pd.DataFrame({"mAP50 (this run)": {k: round(v / 100, 3) for k, v in res9.items()}, "report": {k: PAPER["T9"].get(k, np.nan) for k in res9}}); display(T9); T9.to_csv(OUT / "table9_design_earlier_protocol.csv")
    # ---------------- Table VIII (unfreezing detector layers, AP / AP50)
    def trained_det(label, **kw):
        ad, pipe, _ = train_adapter(enh, epochs=kw.pop("epochs", EPOCHS), **kw); y = train_adapter.last_yolo
        out = ultra_val(pipe, y, label); pipe.close(); return out
    res8["Detector only, last 4 layers, 5 ep."] = trained_det("d4", no_adapter=True, unfreeze_det=4, lam=0.0)
    res8["Hidden-8 adapter + last 4 layers (lambda=10)"] = trained_det("a8d4", hidden=8, unfreeze_det=4, lam=10.0)
    res8["Detector only, last 8 layers, 8 ep."] = trained_det("d8", no_adapter=True, unfreeze_det=8, lam=0.0, epochs=1 if QUICK else 8)
    res8["Hidden-8 adapter + last 8 layers (lambda=1, 8 ep.)"] = trained_det("a8d8", hidden=8, unfreeze_det=8, lam=1.0, epochs=1 if QUICK else 8)
    res8["Whole detector fine-tuned on enhanced"] = ultra_val(EnhPipe(enh, None, "none"), ft, "det_ft2")
    ad, pipe, _ = train_adapter(enh, "last", 16, lam=1.0, epochs=EPOCHS); res8["Frozen detector + DFA-16 (lambda=1)"] = ultra_val(pipe, det0, "dfa"); pipe.close()
    T8 = pd.DataFrame({k: [round(v[0], 1), round(v[1], 1)] for k, v in res8.items()}, index=["AP", "AP50"]).T; display(T8); T8.to_csv(OUT / "table8_unfreezing_earlier_protocol.csv")
    print("report (Table VIII): 62.4/82.8, 54.1/74.5, 62.2/82.6, 62.5/82.5, 59.3/79.8, 62.3/83.0 ; (Table IX): see the right column above")
else:
    print("Section 12 skipped (RUN_EARLIER = False). The report's Tables VIII and IX are labelled as the earlier protocol.")

# ======== 16_summary_of_self_checks ========
S = pd.DataFrame(CHECKS, columns=["section", "item", "computed", "report", "diff", "result"])
S.to_csv(OUT / "self_checks.csv", index=False)
agg = S.groupby("section")["result"].value_counts().unstack(fill_value=0)
display(agg)
n_ok, n_diff = int((S.result == "OK ").sum()), int((S.result == "DIFF").sum())
print(f"{n_ok} values within tolerance of the report, {n_diff} outside, {int((S.result == 'info').sum())} informational")
display(S[S.result == "DIFF"])
print("all outputs are in:", OUT)