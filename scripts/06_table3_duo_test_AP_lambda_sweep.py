# 06_table3_duo_test_AP_lambda_sweep.py  (notebook cell 12). Needs the names defined by the earlier scripts in this folder, in numeric order.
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
