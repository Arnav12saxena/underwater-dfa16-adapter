# 15_tables8_9_unfreezing_and_structural_ablations.py  (notebook cell 30). Needs the names defined by the earlier scripts in this folder, in numeric order.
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
