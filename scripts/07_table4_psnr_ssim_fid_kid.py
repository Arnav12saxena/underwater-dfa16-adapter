# 07_table4_psnr_ssim_fid_kid.py  (notebook cell 14). Needs the names defined by the earlier scripts in this folder, in numeric order.
from torchmetrics.functional.image import peak_signal_noise_ratio as tm_psnr, structural_similarity_index_measure as tm_ssim
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance

def quality_vs_raw(pipe):
    ps, ss = [], []
    fid = FrechetInceptionDistance(feature=2048).to(dev); kid = KernelInceptionDistance(subset_size=min(100, len(names_t)), feature=2048).to(dev)
    for i in range(0, len(names_t), 25):
        raw, enh_ = [], []
        for n in names_t[i:i + 25]:
            im = Image.open(f"{IMG_TEST}/{n}").convert("RGB")
            raw.append(np.asarray(SQUASH(im))); enh_.append(pipe.small(im))
        r = torch.from_numpy(np.stack(raw)).permute(0, 3, 1, 2).to(dev); e = torch.from_numpy(np.stack(enh_)).permute(0, 3, 1, 2).to(dev)
        ps.append(tm_psnr(e.float(), r.float(), data_range=255.0, dim=(1, 2, 3), reduction="none").cpu().numpy())
        ss.append(tm_ssim(e.float(), r.float(), data_range=255.0, reduction="none").cpu().numpy())
        fid.update(r, real=True); fid.update(e, real=False); kid.update(r, real=True); kid.update(e, real=False)
    return dict(PSNR=float(np.concatenate(ps).mean()), SSIM=float(np.concatenate(ss).mean()), FID=float(fid.compute()), KID=float(kid.compute()[0]))

t4 = {}
for lam in list(LAMS) + ["None"]:
    def run(lam=lam):
        pipe = EnhPipe(enh, None, "none") if lam == "None" else EnhPipe(enh, load_adapter(adapter_path(0, lam)), "last")
        try:
            return quality_vs_raw(pipe)
        finally:
            pipe.close()
    t4[str(lam)] = cached(f"quality::{lam}", run)
T4 = pd.DataFrame(t4).T.round(4); T4.index.name = "lambda"; T4.to_csv(OUT / "table4_quality_vs_raw.csv"); display(T4)
print("self-check against the report:")
for k, ref in PAPER["T4"].items():
    for col, r, tol in zip(("PSNR", "SSIM", "FID", "KID"), ref, (0.4, 0.01, 3.0, 0.004)):
        check("T4", f"lambda={k} {col}", t4[k][col], r, tol)
