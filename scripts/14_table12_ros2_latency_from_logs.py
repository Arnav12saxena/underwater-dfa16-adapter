# 14_table12_ros2_latency_from_logs.py  (notebook cell 28). Needs the names defined by the earlier scripts in this folder, in numeric order.
MODES = ["detector_only", "enhancer", "enhancer_adapter"]
MODE_LABEL = {"detector_only": "Detector only", "enhancer": "Enhancer", "enhancer_adapter": "Enhancer + adapter"}
t12 = {}
for hz, folder in ROS_LOGS.items():
    for m in MODES:
        runs = [json.load(open(p)) for p in sorted(Path(folder).glob(f"r*_{m}.json"))]
        med, mean, p95 = [r["total_median_ms"] for r in runs], [r["total_mean_ms"] for r in runs], [r["total_p95_ms"] for r in runs]
        t12[(hz, m)] = dict(n=len(runs), med=np.mean(med), med_sd=np.std(med, ddof=1), mean=np.mean(mean), mean_sd=np.std(mean, ddof=1), p95=np.mean(p95),
                            enh_ms=np.mean([r["enhancer_ms"] for r in runs]), det_ms=np.mean([r["detector_ms"] for r in runs]))
rows12 = []
for m in MODES:
    row = [MODE_LABEL[m]]
    for hz in ROS_LOGS:
        v = t12[(hz, m)]; row += [f"{v['med']:.1f}+-{v['med_sd']:.1f}", f"{v['mean']:.0f}+-{v['mean_sd']:.0f}", f"{v['p95']:.0f}"]
    rows12.append(row)
T12 = pd.DataFrame(rows12, columns=["Mode"] + [f"{hz} Hz {c}" for hz in ROS_LOGS for c in ("median", "mean", "p95")]).set_index("Mode")
T12.to_csv(OUT / "table12_ros2_latency.csv"); display(T12)
REF12 = {(5, "detector_only"): 38.1, (5, "enhancer"): 57.6, (5, "enhancer_adapter"): 61.1, (10, "detector_only"): 37.1, (10, "enhancer"): 53.5, (10, "enhancer_adapter"): 60.0}
print("self-check against the report (median ms):")
for k, ref in REF12.items():
    if k in t12:
        check("T12", f"{k[0]} Hz {MODE_LABEL[k[1]]} median", t12[k]["med"], ref, 0.06)
print("stage split (mean ms): enhancer stage", {f"{k[0]}Hz {k[1]}": round(v["enh_ms"]) for k, v in t12.items() if k[1] != "detector_only"}, "| detector stage", {f"{k[0]}Hz {k[1]}": round(v["det_ms"]) for k, v in t12.items()})

fig, ax = plt.subplots(figsize=(5.6, 3.4)); w = 0.36
for j, (hz, c) in enumerate(zip(ROS_LOGS, ["#12355b", "#1a9a8a"])):
    xs = np.arange(len(MODES)) + (j - 0.5) * w
    ax.bar(xs, [t12[(hz, m)]["med"] for m in MODES], w, yerr=[t12[(hz, m)]["med_sd"] for m in MODES], capsize=2, color=c, label=f"median, {hz} Hz")
    ax.scatter(xs, [t12[(hz, m)]["mean"] for m in MODES], marker="D", color=["#e9c46a", "#e76f51"][j], edgecolor="k", linewidth=0.5, zorder=3, label=f"mean, {hz} Hz")
ax.set_xticks(range(len(MODES))); ax.set_xticklabels([MODE_LABEL[m] for m in MODES]); ax.set_ylabel("end-to-end latency (ms)"); ax.legend(fontsize=7, frameon=False, ncol=2)
ax.spines[["top", "right"]].set_visible(False); plt.tight_layout(); plt.savefig(OUT / "fig9_ros2_latency.png", dpi=200); plt.show()
