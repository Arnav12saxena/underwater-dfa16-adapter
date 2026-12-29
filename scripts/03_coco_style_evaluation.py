# 03_coco_style_evaluation.py  (notebook cell 6). Needs the names defined by the earlier scripts in this folder, in numeric order.
CLASS_ABBR = ["Ho", "Ec", "Sc", "St"]      # holothurian, echinus, scallop, starfish

def collect(proc_fn, names, img_dir=IMG_TEST, lab_dir=LAB_TEST, det=None, nc=4):
    """Per-image ground truth and detections (top 100 by score, as COCO AP uses)."""
    det = det or get_det("YOLOv8n")
    images, gann, gdet = [], defaultdict(list), defaultdict(list)
    for i, n in enumerate(names):
        im = Image.open(f"{img_dir}/{n}").convert("RGB"); W, H = im.size
        images.append(dict(id=i, width=W, height=H, file_name=n))
        for c, cx, cy, w, h in read_labels(f"{lab_dir}/{os.path.splitext(n)[0]}.txt"):
            bw, bh = float(w) * W, float(h) * H
            gann[i].append(dict(category_id=int(c), iscrowd=0, area=bw * bh, bbox=[float(cx) * W - bw / 2, float(cy) * H - bh / 2, bw, bh]))
        arr = np.asarray(im) if proc_fn is None else proc_fn(im)
        r = det.predict(cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2BGR), imgsz=640, conf=0.001, iou=0.7, max_det=300,
                        verbose=False, device=DEV_ARG)[0]
        if r.boxes is not None and len(r.boxes):
            sc = r.boxes.conf.cpu().numpy(); order = np.argsort(-sc)[:100]
            xyxy, cl = r.boxes.xyxy.cpu().numpy()[order], r.boxes.cls.cpu().numpy().astype(int)[order]
            for (x1, y1, x2, y2), s, c in zip(xyxy, sc[order], cl):
                gdet[i].append(dict(category_id=int(c), score=float(s), bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)]))
    return images, gann, gdet

def ap_stats(idx, data, nc=4, backend=None):
    """COCO metrics (percent) on the images in idx (repeats allowed, used by the bootstrap)."""
    images, gann, gdet = data
    ims, an, dt, aid = [], [], [], 1
    for new, i in enumerate(idx):
        im = dict(images[i]); im["id"] = new; ims.append(im)
        for a in gann[i]:
            b = dict(a); b["image_id"] = new; b["id"] = aid; aid += 1; an.append(b)
        for d in gdet[i]:
            e = dict(d); e["image_id"] = new; dt.append(e)
    COCO_cls, CO = backend or (COCO, COCOeval)
    gt = COCO_cls(); gt.dataset = dict(images=ims, annotations=an, categories=[dict(id=k, name=str(k)) for k in range(nc)])
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        if not dt:
            return dict(AP=0, AP50=0, AP75=0, APS=0, APM=0, APL=0, **{k: 0 for k in CLASS_ABBR})
        ev = CO(gt, gt.loadRes(dt), "bbox"); ev.evaluate(); ev.accumulate(); ev.summarize()
    s = ev.stats
    prec = ev.eval["precision"]                      # [IoU, recall, class, area, maxDets]
    per = []
    for k in range(nc):
        p = prec[:, :, k, 0, 2]; p = p[p > -1]; per.append(100 * float(p.mean()) if p.size else 0.0)
    out = dict(AP=100 * s[0], AP50=100 * s[1], AP75=100 * s[2], APS=100 * s[3], APM=100 * s[4], APL=100 * s[5])
    out.update({a: v for a, v in zip(CLASS_ABBR, per)})
    return {k: float(v) for k, v in out.items()}

def coco_eval(proc_fn, names=None, img_dir=IMG_TEST, lab_dir=LAB_TEST, det=None):
    names = names or names_t
    data = collect(proc_fn, names, img_dir, lab_dir, det)
    return ap_stats(list(range(len(names))), data)

print("evaluation ready")
