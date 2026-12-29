# 01_config_paths_cache_paper_values.py  (notebook cell 2). Needs the names defined by the earlier scripts in this folder, in numeric order.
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
