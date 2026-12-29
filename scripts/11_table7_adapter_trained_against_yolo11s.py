# 11_table7_adapter_trained_against_yolo11s.py  (notebook cell 22). Needs the names defined by the earlier scripts in this folder, in numeric order.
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
