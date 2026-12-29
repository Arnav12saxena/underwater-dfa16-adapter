# 13_table11_params_gflops_latency.py  (notebook cell 26). Needs the names defined by the earlier scripts in this folder, in numeric order.
from torch.utils.flop_counter import FlopCounterMode

@torch.no_grad()
def gflops(model, shape):
    x = torch.zeros(shape, device=dev)
    with FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / 1e9

def mean_latency(det, proc_fn, names, warm=20):
    ims = [Image.open(f"{IMG_TEST}/{n}").convert("RGB") for n in names]
    def one(im):
        arr = np.asarray(im) if proc_fn is None else proc_fn(im)
        det.predict(cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2BGR), imgsz=640, conf=0.25, verbose=False, device=DEV_ARG)
    for im in ims[:warm]:
        one(im)
    ts = []
    for im in ims:
        if dev.type == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter(); one(im)
        if dev.type == "cuda": torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(ts))

lat_names = names_t[:200]
p_e = EnhPipe(enh, None, "none"); p_a = EnhPipe(enh, load_adapter(adapter_path(0, 1)), "last")
lat = {}
for d in DET:
    lat[d] = cached(f"lat::{d}", lambda d=d: [mean_latency(get_det(d), None, lat_names), mean_latency(get_det(d), p_e, lat_names), mean_latency(get_det(d), p_a, lat_names)])
ad_mod = load_adapter(adapter_path(0, 1))
y8 = copy.deepcopy(get_det("YOLOv8n").model).fuse().eval().to(dev)
for p in y8.parameters():
    p.requires_grad_(False)
t11 = {"enhancer params": n_params(enh), "adapter params": n_params(ad_mod), "YOLOv8n params (fused)": n_params(y8),
       "enhancer GFLOPs (256x256)": gflops(enh, (1, 3, 256, 256)), "adapter GFLOPs (64x256x256)": gflops(ad_mod, (1, 64, 256, 256)), "YOLOv8n GFLOPs (640x640)": gflops(y8, (1, 3, 640, 640))}
l8 = lat["YOLOv8n"]
T11 = pd.DataFrame([["Enhancer (Shallow-UWnet)", f"{t11['enhancer params']:,}", f"{t11['enhancer GFLOPs (256x256)']:.1f}", f"+{l8[1] - l8[0]:.1f}"],
                    ["DFA-16 adapter", f"{t11['adapter params']:,}", f"{t11['adapter GFLOPs (64x256x256)']:.2f}", f"<= {max(l8[2] - l8[1], 0):.1f}"],
                    ["YOLOv8n (fused)", f"{t11['YOLOv8n params (fused)']/1e6:.2f}M", f"{t11['YOLOv8n GFLOPs (640x640)']:.1f}", f"{l8[0]:.1f}"],
                    ["Pipeline: detector only", "", "", f"{l8[0]:.1f}"], ["Pipeline: + enhancer", "", "", f"{l8[1]:.1f}"], ["Pipeline: + enhancer + adapter", "", "", f"{l8[2]:.1f}"]],
                   columns=["Component", "Params", "GFLOPs", "Latency (ms)"]).set_index("Component")
T11.to_csv(OUT / "table11_params_flops_latency.csv"); display(T11)
print("self-check against the report:")
check("T11", "enhancer params", t11["enhancer params"], PAPER["T11"]["enhancer params"], 0); check("T11", "adapter params", t11["adapter params"], PAPER["T11"]["adapter params"], 0)
check("T11", "enhancer GFLOPs", t11["enhancer GFLOPs (256x256)"], PAPER["T11"]["enhancer GFLOPs"], 0.6); check("T11", "adapter GFLOPs", t11["adapter GFLOPs (64x256x256)"], PAPER["T11"]["adapter GFLOPs"], 0.02)
check("T11", "YOLOv8n GFLOPs", t11["YOLOv8n GFLOPs (640x640)"], PAPER["T11"]["YOLOv8n GFLOPs"], 0.6)
for nm, got, ref in (("latency detector only (ms)", l8[0], 24.3), ("latency + enhancer (ms)", l8[1], 29.1), ("latency + enhancer + adapter (ms)", l8[2], 30.2)):
    check("T11", nm, got, ref, None)
print("pipeline FPS across detectors:", {d: round(1000 / v[2], 1) for d, v in lat.items()}, "(report: 25.8 to 33.1)")

fig, ax = plt.subplots(figsize=(6.0, 3.2)); w = 0.26
for i, (lab, c) in enumerate(zip(["Detector only", "+ enhancer", "+ enhancer + adapter"], ["#12355b", "#9aa5b1", "#1a9a8a"])):
    ax.bar(np.arange(len(lat)) + (i - 1) * w, [v[i] for v in lat.values()], w, label=lab, color=c)
ax.set_xticks(range(len(lat))); ax.set_xticklabels(list(lat)); ax.set_ylabel("mean latency (ms)"); ax.legend(fontsize=7, frameon=False, ncol=3)
ax.spines[["top", "right"]].set_visible(False); plt.tight_layout(); plt.savefig(OUT / "fig6_latency.png", dpi=200); plt.show()
p_e.close(); p_a.close()
