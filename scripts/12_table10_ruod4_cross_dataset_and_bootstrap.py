# 12_table10_ruod4_cross_dataset_and_bootstrap.py  (notebook cell 24). Needs the names defined by the earlier scripts in this folder, in numeric order.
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
