# 04_adapter_training_loop_detection_plus_L1.py  (notebook cell 8). Needs the names defined by the earlier scripts in this folder, in numeric order.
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
