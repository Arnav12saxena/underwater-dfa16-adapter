# 05_ensure_detectors_and_adapters.py  (notebook cell 10). Needs the names defined by the earlier scripts in this folder, in numeric order.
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
