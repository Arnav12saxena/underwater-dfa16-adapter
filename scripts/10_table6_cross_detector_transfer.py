# 10_table6_cross_detector_transfer.py  (notebook cell 20). Needs the names defined by the earlier scripts in this folder, in numeric order.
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
