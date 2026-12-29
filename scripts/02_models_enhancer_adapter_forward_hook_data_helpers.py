# 02_models_enhancer_adapter_forward_hook_data_helpers.py  (notebook cell 4). Needs the names defined by the earlier scripts in this folder, in numeric order.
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
