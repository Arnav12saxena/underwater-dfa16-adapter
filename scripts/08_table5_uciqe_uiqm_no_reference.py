# 08_table5_uciqe_uiqm_no_reference.py  (notebook cell 16). Needs the names defined by the earlier scripts in this folder, in numeric order.
try:
    from quality_scores import uciqe, uiqm_style
    print("using your quality_scores.py")
except Exception:
    print("quality_scores.py not found: using the built-in re-implementations")
    def uciqe(rgb):
        lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        L, a, b = lab[..., 0] / 100.0, lab[..., 1] / 100.0, lab[..., 2] / 100.0
        chroma = np.sqrt(a * a + b * b); l = np.sort(L.ravel()); k = max(1, int(0.01 * l.size))
        sat = chroma / (np.sqrt(chroma ** 2 + L ** 2) + 1e-6)
        return float(0.4680 * chroma.std() + 0.2745 * (l[-k:].mean() - l[:k].mean()) + 0.2576 * sat.mean())
    def _trim_mean(x, a=0.1):
        x = np.sort(x.ravel()); k = int(a * x.size); x = x[k:x.size - k]; return x.mean(), x.var()
    def _eme(ch, blk=8):
        h, w = ch.shape; h, w = h - h % blk, w - w % blk; v = ch[:h, :w].reshape(h // blk, blk, w // blk, blk).transpose(0, 2, 1, 3).reshape(-1, blk * blk)
        mx, mn = v.max(1), v.min(1); ok = (mx > 0) & (mn > 0); return float(2.0 / v.shape[0] * np.sum(np.log(mx[ok] / mn[ok]))) if ok.any() else 0.0
    def uiqm_style(rgb):
        im = rgb.astype(np.float64); R, G, B = im[..., 0], im[..., 1], im[..., 2]
        mrg, vrg = _trim_mean(R - G); myb, vyb = _trim_mean((R + G) / 2 - B)
        uicm = -0.0268 * np.sqrt(mrg ** 2 + myb ** 2) + 0.1586 * np.sqrt(vrg + vyb)
        sob = lambda c: np.hypot(cv2.Sobel(c, cv2.CV_64F, 1, 0), cv2.Sobel(c, cv2.CV_64F, 0, 1))
        uism = sum(w * _eme(sob(c) * c) for w, c in ((0.299, R), (0.587, G), (0.114, B)))
        gray = im.mean(2); h, w = gray.shape; v = gray[:h - h % 8, :w - w % 8].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
        uicon = float(np.mean((v.max(1) - v.min(1)) / (v.max(1) + v.min(1) + 1e-6)))        # simplified contrast term
        return float(0.0282 * uicm + 0.2953 * uism + 3.5753 * uicon)

names_nr = names_t[:300]
def nr_scores(small_fn):
    u, q = [], []
    for n in names_nr:
        arr = small_fn(Image.open(f"{IMG_TEST}/{n}").convert("RGB")); u.append(uciqe(arr)); q.append(uiqm_style(arr))
    return dict(UCIQE=float(np.mean(u)), UCIQE_sd=float(np.std(u)), UIQM=float(np.mean(q)), UIQM_sd=float(np.std(q)))

def csmall(kind):
    return classical(kind, small=True)

def pipe_small(lam):
    pipe = EnhPipe(enh, None, "none") if lam is None else EnhPipe(enh, load_adapter(adapter_path(0, lam)), "last")
    return pipe

t5 = {}
t5["Raw (256)"] = cached("nr::raw", lambda: nr_scores(lambda im: np.asarray(SQUASH(im))))
for label, lam in (("Frozen enhancer", None), ("DFA-16 l=1", 1), ("DFA-16 l=0", 0)):
    def run(lam=lam):
        p = pipe_small(lam)
        try:
            return nr_scores(p.small)
        finally:
            p.close()
    t5[label] = cached(f"nr::{label}", run)
t5["CLAHE"] = cached("nr::clahe", lambda: nr_scores(csmall("clahe")))
t5["Gray-world"] = cached("nr::gray", lambda: nr_scores(csmall("gray")))
T5 = pd.DataFrame({k: [f"{v['UCIQE']:.3f}+-{v['UCIQE_sd']:.3f}", f"{v['UIQM']:.2f}+-{v['UIQM_sd']:.2f}"] for k, v in t5.items()}, index=["UCIQE", "UIQM-style"]).T
T5.to_csv(OUT / "table5_no_reference.csv"); display(T5)
print("self-check against the report (informational unless you supplied your own functions):")
for k, (u, q) in PAPER["T5"].items():
    check("T5", f"{k} UCIQE", t5[k]["UCIQE"], u, None); check("T5", f"{k} UIQM-style", t5[k]["UIQM"], q, None)
