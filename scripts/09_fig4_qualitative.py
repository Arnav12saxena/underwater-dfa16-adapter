# 09_fig4_qualitative.py  (notebook cell 18). Needs the names defined by the earlier scripts in this folder, in numeric order.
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
